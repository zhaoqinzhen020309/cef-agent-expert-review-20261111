from __future__ import annotations

import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from agent_ahd.core.eoh_timeout import execute_candidate_with_timeout
from agent_ahd.problems.base import (
    CandidateExecutionResult,
    CandidateTask,
    EntryContract,
    EvaluationBudget,
    EvaluationResult,
    ProblemSpec,
)
from agent_ahd.problems.tsp_gls.get_instance import GetData


CONTRACT_ID = "tsp_gls_complete_solver_v1"
ENTRY_CONTRACT = EntryContract(
    class_name="SearchStrategy",
    method_name="solve",
    parameters=("self", "distance_matrix", "deadline", "iteration_limit", "seed"),
)
SPEC = ProblemSpec(
    name="tsp_gls",
    root_dir=Path(__file__).resolve().parents[1] / "problems" / "tsp_gls",
    entry_class_name="SearchStrategy",
    solver_filename="solver.py",
    gap_unit="percent",
    evaluator_name="tsp_gls_evaluator",
)


class InvalidRouteError(ValueError):
    pass


@dataclass(frozen=True)
class TSPCandidateInput:
    candidate_id: str
    candidate_path: Path
    instances: tuple[np.ndarray, ...]
    opt_costs: tuple[float, ...]
    instance_ids: tuple[str, ...]
    budget: EvaluationBudget
    split: str
    collect_diagnostics: bool = False


@dataclass(frozen=True)
class TSPEvaluationUnit:
    candidate_index: int
    seed_index: int
    instance_index: int
    candidate_id: str
    candidate_path: Path
    instance: np.ndarray
    seed: int
    time_limit: float
    ite_max: int
    collect_diagnostics: bool


def normalized_gap_percent(cost: float, optimum: float) -> float:
    gap = (float(cost) / float(optimum) - 1.0) * 100.0
    if gap < -1e-9:
        raise ValueError(
            f"route cost {cost} is below the declared optimum {optimum}"
        )
    return max(0.0, gap)


def validate_route(route: object, node_count: int) -> tuple[int, ...]:
    if isinstance(route, np.ndarray):
        if route.ndim != 1:
            raise InvalidRouteError("route must be one-dimensional")
        values = tuple(route.tolist())
    else:
        try:
            values = tuple(route)  # type: ignore[arg-type]
        except TypeError as exc:
            raise InvalidRouteError("route must be iterable") from exc

    if len(values) != node_count:
        raise InvalidRouteError(
            f"route length {len(values)} does not match node count {node_count}"
        )
    if any(
        isinstance(value, bool) or not isinstance(value, (int, np.integer))
        for value in values
    ):
        raise InvalidRouteError("route must contain integer node identifiers")

    normalized = tuple(int(value) for value in values)
    if set(normalized) != set(range(node_count)):
        raise InvalidRouteError("route must contain every node exactly once")
    return normalized


def route_cost(distance_matrix: np.ndarray, route: tuple[int, ...]) -> float:
    return float(
        sum(
            distance_matrix[route[index], route[(index + 1) % len(route)]]
            for index in range(len(route))
        )
    )


def evaluate_candidate_on_instances(
    *,
    candidate_id: str,
    candidate_path: str | Path,
    instances: Iterable[np.ndarray],
    opt_costs: Iterable[float],
    instance_ids: Iterable[str] | None = None,
    budget: EvaluationBudget,
    candidate_timeout: float,
    split: str = "train",
    collect_diagnostics: bool = False,
) -> EvaluationResult:
    start = time.monotonic()
    instance_list = [np.asarray(instance) for instance in instances]
    optimum_list = [float(cost) for cost in opt_costs]
    instance_id_list = list(instance_ids or ())
    if not instance_id_list:
        instance_id_list = [f"train_{index:04d}" for index in range(len(instance_list))]
    _validate_instance_data(instance_list, optimum_list, instance_id_list)

    execution = execute_candidate_with_timeout(
        candidate_id=candidate_id,
        candidate_path=candidate_path,
        instances=instance_list,
        budget=budget,
        timeout=candidate_timeout,
        entry_contract=ENTRY_CONTRACT,
        collect_diagnostics=collect_diagnostics,
    )
    return _score_execution(
        candidate_id=candidate_id,
        execution=execution,
        instances=instance_list,
        opt_costs=optimum_list,
        instance_ids=instance_id_list,
        budget=budget,
        split=split,
        runtime_sec=time.monotonic() - start,
    )


def build_evaluation_units(
    candidate_inputs: Iterable[TSPCandidateInput],
) -> list[TSPEvaluationUnit]:
    units = []
    for candidate_index, candidate in enumerate(candidate_inputs):
        _validate_candidate_input(candidate)
        for seed_index, seed in enumerate(candidate.budget.resolved_seeds):
            for instance_index, instance in enumerate(candidate.instances):
                units.append(
                    TSPEvaluationUnit(
                        candidate_index=candidate_index,
                        seed_index=seed_index,
                        instance_index=instance_index,
                        candidate_id=candidate.candidate_id,
                        candidate_path=candidate.candidate_path,
                        instance=instance,
                        seed=seed,
                        time_limit=candidate.budget.time_limit,
                        ite_max=candidate.budget.ite_max,
                        collect_diagnostics=candidate.collect_diagnostics,
                    )
                )
    return units


def evaluate_candidate_inputs_parallel(
    candidate_inputs: Iterable[TSPCandidateInput],
    *,
    max_workers: int,
    per_candidate_timeout: float | None = None,
) -> list[EvaluationResult]:
    inputs = list(candidate_inputs)
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    if not inputs:
        return []

    units = build_evaluation_units(inputs)
    executions: dict[tuple[int, int, int], CandidateExecutionResult] = {}
    units_by_candidate: dict[int, deque[TSPEvaluationUnit]] = {
        candidate_index: deque() for candidate_index in range(len(inputs))
    }
    for unit in units:
        units_by_candidate[unit.candidate_index].append(unit)
    worker_count = min(max_workers, len(inputs))

    def submit_next(executor, candidate_index, futures) -> bool:
        pending = units_by_candidate[candidate_index]
        if not pending:
            return False
        unit = pending.popleft()
        future = executor.submit(
            _evaluate_unit,
            unit,
            _unit_timeout(inputs[unit.candidate_index], per_candidate_timeout),
        )
        futures[future] = unit
        return True

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {}
        waiting_candidates = deque(range(len(inputs)))
        while waiting_candidates and len(futures) < worker_count:
            submit_next(executor, waiting_candidates.popleft(), futures)

        while futures:
            future = next(as_completed(tuple(futures)))
            unit = futures.pop(future)
            execution = future.result()
            executions[
                unit.candidate_index,
                unit.seed_index,
                unit.instance_index,
            ] = execution
            if execution.valid and submit_next(
                executor,
                unit.candidate_index,
                futures,
            ):
                continue
            if waiting_candidates:
                submit_next(executor, waiting_candidates.popleft(), futures)

    return [
        _aggregate_candidate_execution(candidate_index, candidate, executions)
        for candidate_index, candidate in enumerate(inputs)
    ]


def evaluate_task_batch(
    tasks: Iterable[CandidateTask],
    *,
    max_workers: int,
    per_candidate_timeout: float | None,
) -> list[EvaluationResult]:
    task_list = list(tasks)
    dataset_cache: dict[
        tuple[Path | None, str, tuple[str, ...], int],
        tuple[tuple[np.ndarray, ...], tuple[float, ...], tuple[str, ...]],
    ] = {}
    inputs = []
    for task in task_list:
        if task.evaluator_function != "evaluate_candidate_file":
            raise ValueError(
                f"unsupported batch evaluator function: {task.evaluator_function}"
            )
        if task.split not in {"train", "validation"}:
            raise ValueError(
                f"pickle TSP evaluator cannot handle split {task.split}"
            )
        cache_key = (
            task.data_path,
            task.split,
            task.instance_ids,
            task.budget.n_instances,
        )
        if cache_key not in dataset_cache:
            loader = GetData(
                task.budget.n_instances,
                datafile=task.data_path,
                instance_ids=task.instance_ids,
            )
            _coords, instances, opt_costs = loader.load_instances()
            dataset_cache[cache_key] = (
                tuple(np.asarray(instance) for instance in instances),
                tuple(float(cost) for cost in opt_costs),
                tuple(loader.resolved_instance_ids()),
            )
        instances, opt_costs, instance_ids = dataset_cache[cache_key]
        inputs.append(
            TSPCandidateInput(
                candidate_id=task.candidate_id,
                candidate_path=task.candidate_path,
                instances=instances,
                opt_costs=opt_costs,
                instance_ids=instance_ids,
                budget=task.budget,
                split=task.split,
                collect_diagnostics=task.collect_diagnostics,
            )
        )
    return evaluate_candidate_inputs_parallel(
        inputs,
        max_workers=max_workers,
        per_candidate_timeout=per_candidate_timeout,
    )


def _evaluate_unit(
    unit: TSPEvaluationUnit,
    timeout: float,
) -> CandidateExecutionResult:
    budget = EvaluationBudget(
        n_instances=1,
        time_limit=unit.time_limit,
        ite_max=unit.ite_max,
        seed=unit.seed,
        seeds=(unit.seed,),
    )
    return execute_candidate_with_timeout(
        candidate_id=unit.candidate_id,
        candidate_path=unit.candidate_path,
        instances=[unit.instance],
        budget=budget,
        timeout=timeout,
        entry_contract=ENTRY_CONTRACT,
        collect_diagnostics=unit.collect_diagnostics,
    )


def _aggregate_candidate_execution(
    candidate_index: int,
    candidate: TSPCandidateInput,
    executions: dict[tuple[int, int, int], CandidateExecutionResult],
) -> EvaluationResult:
    seed_count = len(candidate.budget.resolved_seeds)
    instance_count = len(candidate.instances)
    ordered_keys = [
        (candidate_index, seed_index, instance_index)
        for seed_index in range(seed_count)
        for instance_index in range(instance_count)
    ]
    ordered = [executions[key] for key in ordered_keys if key in executions]
    runtime_sec = sum(execution.runtime_sec for execution in ordered)
    failed = next((execution for execution in ordered if not execution.valid), None)
    if failed is not None:
        return EvaluationResult(
            candidate_id=candidate.candidate_id,
            valid=False,
            score=None,
            gap_unit=SPEC.gap_unit,
            runtime_sec=runtime_sec,
            contract_id=CONTRACT_ID,
            error_type=failed.error_type,
            error_message=failed.error_message,
            timeout_timing=(
                dict(failed.timeout_timing)
                if failed.timeout_timing is not None
                else None
            ),
        )
    if len(ordered) != len(ordered_keys):
        raise RuntimeError(
            f"candidate {candidate.candidate_id} evaluation ended without a terminal "
            "failure or all requested units"
        )

    routes_by_seed: list[list[object]] = []
    runtime_matrix: list[list[float]] = []
    termination_matrix: list[list[str]] = []
    diagnostics_matrix: list[list[dict[str, object]]] | None = (
        [] if candidate.collect_diagnostics else None
    )
    for seed_index in range(seed_count):
        seed_routes = []
        seed_runtimes = []
        seed_terminations = []
        seed_diagnostics = []
        for instance_index in range(instance_count):
            execution = executions[candidate_index, seed_index, instance_index]
            if (
                execution.routes_by_seed is None
                or len(execution.routes_by_seed) != 1
                or len(execution.routes_by_seed[0]) != 1
                or execution.runtime_matrix is None
                or execution.termination_matrix is None
            ):
                return _result_count_mismatch(candidate.candidate_id, runtime_sec)
            seed_routes.append(execution.routes_by_seed[0][0])
            seed_runtimes.append(execution.runtime_matrix[0][0])
            seed_terminations.append(execution.termination_matrix[0][0])
            if candidate.collect_diagnostics:
                if execution.diagnostics_matrix is None:
                    return _result_count_mismatch(candidate.candidate_id, runtime_sec)
                seed_diagnostics.append(execution.diagnostics_matrix[0][0])
        routes_by_seed.append(seed_routes)
        runtime_matrix.append(seed_runtimes)
        termination_matrix.append(seed_terminations)
        if diagnostics_matrix is not None:
            diagnostics_matrix.append(seed_diagnostics)

    execution = CandidateExecutionResult(
        candidate_id=candidate.candidate_id,
        valid=True,
        routes=routes_by_seed[0],
        routes_by_seed=routes_by_seed,
        runtime_matrix=runtime_matrix,
        termination_matrix=termination_matrix,
        diagnostics_matrix=diagnostics_matrix,
        seeds=list(candidate.budget.resolved_seeds),
        runtime_sec=runtime_sec,
    )
    return _score_execution(
        candidate_id=candidate.candidate_id,
        execution=execution,
        instances=list(candidate.instances),
        opt_costs=list(candidate.opt_costs),
        instance_ids=list(candidate.instance_ids),
        budget=candidate.budget,
        split=candidate.split,
        runtime_sec=runtime_sec,
    )


def _score_execution(
    *,
    candidate_id: str,
    execution: CandidateExecutionResult,
    instances: list[np.ndarray],
    opt_costs: list[float],
    instance_ids: list[str],
    budget: EvaluationBudget,
    split: str,
    runtime_sec: float,
) -> EvaluationResult:
    if not execution.valid or execution.routes is None:
        return EvaluationResult(
            candidate_id=candidate_id,
            valid=False,
            score=None,
            gap_unit=SPEC.gap_unit,
            runtime_sec=execution.runtime_sec,
            contract_id=CONTRACT_ID,
            error_type=execution.error_type,
            error_message=execution.error_message,
            timeout_timing=(
                dict(execution.timeout_timing)
                if execution.timeout_timing is not None
                else None
            ),
        )
    routes_by_seed = execution.routes_by_seed or (
        [execution.routes] if execution.routes is not None else None
    )
    if routes_by_seed is None or any(
        len(routes) != len(instances) for routes in routes_by_seed
    ):
        return _result_count_mismatch(candidate_id, runtime_sec)

    try:
        gap_matrix = []
        for seed_routes in routes_by_seed:
            seed_gaps = []
            for matrix, optimum, candidate_route in zip(
                instances,
                opt_costs,
                seed_routes,
            ):
                route = validate_route(candidate_route, len(matrix))
                cost = route_cost(matrix, route)
                seed_gaps.append(normalized_gap_percent(cost, optimum))
            gap_matrix.append(seed_gaps)
    except (InvalidRouteError, ValueError) as exc:
        return EvaluationResult(
            candidate_id=candidate_id,
            valid=False,
            score=None,
            gap_unit=SPEC.gap_unit,
            runtime_sec=runtime_sec,
            contract_id=CONTRACT_ID,
            error_type=(
                "invalid_route"
                if isinstance(exc, InvalidRouteError)
                else "protocol_error"
            ),
            error_message=str(exc),
        )

    per_instance_gaps = [
        float(np.mean([row[index] for row in gap_matrix]))
        for index in range(len(instances))
    ]
    return EvaluationResult(
        candidate_id=candidate_id,
        valid=True,
        score=float(np.mean(gap_matrix)),
        gap_unit=SPEC.gap_unit,
        runtime_sec=runtime_sec,
        contract_id=CONTRACT_ID,
        instance_gaps=per_instance_gaps,
        split=split,
        seeds=list(execution.seeds or budget.resolved_seeds),
        instance_ids=instance_ids,
        gap_matrix=gap_matrix,
        runtime_matrix=execution.runtime_matrix,
        termination_matrix=execution.termination_matrix,
        diagnostics_matrix=execution.diagnostics_matrix,
    )


def _result_count_mismatch(
    candidate_id: str,
    runtime_sec: float,
) -> EvaluationResult:
    return EvaluationResult(
        candidate_id=candidate_id,
        valid=False,
        score=None,
        gap_unit=SPEC.gap_unit,
        runtime_sec=runtime_sec,
        contract_id=CONTRACT_ID,
        error_type="result_count_mismatch",
        error_message="candidate returned the wrong number of routes",
    )


def _validate_candidate_input(candidate: TSPCandidateInput) -> None:
    _validate_instance_data(
        candidate.instances,
        candidate.opt_costs,
        candidate.instance_ids,
    )


def _validate_instance_data(
    instances: Sequence[np.ndarray],
    opt_costs: Sequence[float],
    instance_ids: Sequence[str],
) -> None:
    instance_count = len(instances)
    if instance_count != len(opt_costs):
        raise ValueError("instances and opt_costs must have equal length")
    if instance_count != len(instance_ids):
        raise ValueError("instance_ids and instances must have equal length")


def _unit_timeout(
    candidate: TSPCandidateInput,
    per_candidate_timeout: float | None,
) -> float:
    if per_candidate_timeout is None:
        return candidate.budget.time_limit + 30.0
    nominal_runtime = (
        candidate.budget.time_limit
        * len(candidate.instances)
        * len(candidate.budget.resolved_seeds)
    )
    overhead = max(per_candidate_timeout - nominal_runtime, 0.0)
    return candidate.budget.time_limit + overhead


def evaluate_candidate_file(
    candidate_id: str,
    candidate_path: str | Path,
    budget: EvaluationBudget,
    *,
    candidate_timeout: float,
    split: str = "train",
    instance_ids: Iterable[str] = (),
    data_path: str | Path | None = None,
    collect_diagnostics: bool = False,
) -> EvaluationResult:
    if split not in {"train", "validation"}:
        raise ValueError(f"pickle TSP evaluator cannot handle split {split}")
    loader = GetData(
        budget.n_instances,
        datafile=data_path,
        instance_ids=instance_ids,
    )
    _coords, instances, opt_costs = loader.load_instances()
    return evaluate_candidate_on_instances(
        candidate_id=candidate_id,
        candidate_path=candidate_path,
        instances=instances,
        opt_costs=opt_costs,
        instance_ids=loader.resolved_instance_ids(),
        budget=budget,
        candidate_timeout=candidate_timeout,
        split=split,
        collect_diagnostics=collect_diagnostics,
    )
