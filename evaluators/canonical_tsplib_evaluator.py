from __future__ import annotations

from pathlib import Path
from typing import Iterable

from agent_ahd.evaluators.tsp_gls_evaluator import (
    TSPCandidateInput,
    evaluate_candidate_inputs_parallel,
    evaluate_candidate_on_instances,
)
from agent_ahd.evaluators.tsplib_protocol import (
    CANONICAL_OPTIMAL_COSTS,
    TSPLIB29_INSTANCES,
    load_tsplib_instance,
)
from agent_ahd.problems.base import CandidateTask, EvaluationBudget, EvaluationResult


def evaluate_candidate_manifest(
    candidate_id: str,
    candidate_path: str | Path,
    budget: EvaluationBudget,
    *,
    candidate_timeout: float,
    split: str = "validation",
    instance_ids: tuple[str, ...] = (),
    data_path: str | Path | None = None,
    collect_diagnostics: bool = False,
) -> EvaluationResult:
    if split != "validation":
        raise ValueError(
            f"canonical TSPLIB evaluator only handles validation, got {split}"
        )
    if data_path is None:
        raise ValueError("canonical TSPLIB evaluation requires a data directory")
    root = Path(data_path)
    names = tuple(instance_ids or TSPLIB29_INSTANCES)[: budget.n_instances]
    unknown = set(names) - set(CANONICAL_OPTIMAL_COSTS)
    if unknown:
        raise ValueError(f"missing canonical optimum for: {sorted(unknown)}")
    matrices = [load_tsplib_instance(root / name)[0] for name in names]
    optima = [CANONICAL_OPTIMAL_COSTS[name] for name in names]
    return evaluate_candidate_on_instances(
        candidate_id=candidate_id,
        candidate_path=candidate_path,
        instances=matrices,
        opt_costs=optima,
        instance_ids=names,
        budget=budget,
        candidate_timeout=candidate_timeout,
        split=split,
        collect_diagnostics=collect_diagnostics,
    )


def evaluate_task_batch(
    tasks: Iterable[CandidateTask],
    *,
    max_workers: int,
    per_candidate_timeout: float | None,
) -> list[EvaluationResult]:
    task_list = list(tasks)
    dataset_cache = {}
    inputs = []
    for task in task_list:
        if task.evaluator_function != "evaluate_candidate_manifest":
            raise ValueError(
                f"unsupported batch evaluator function: {task.evaluator_function}"
            )
        if task.split != "validation":
            raise ValueError(
                f"canonical TSPLIB evaluator only handles validation, got {task.split}"
            )
        if task.data_path is None:
            raise ValueError("canonical TSPLIB evaluation requires a data directory")

        names = tuple(task.instance_ids or TSPLIB29_INSTANCES)[
            : task.budget.n_instances
        ]
        unknown = set(names) - set(CANONICAL_OPTIMAL_COSTS)
        if unknown:
            raise ValueError(f"missing canonical optimum for: {sorted(unknown)}")
        cache_key = (task.data_path, names)
        if cache_key not in dataset_cache:
            matrices = tuple(
                load_tsplib_instance(Path(task.data_path) / name)[0]
                for name in names
            )
            optima = tuple(CANONICAL_OPTIMAL_COSTS[name] for name in names)
            dataset_cache[cache_key] = matrices, optima
        matrices, optima = dataset_cache[cache_key]
        inputs.append(
            TSPCandidateInput(
                candidate_id=task.candidate_id,
                candidate_path=task.candidate_path,
                instances=matrices,
                opt_costs=optima,
                instance_ids=names,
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
