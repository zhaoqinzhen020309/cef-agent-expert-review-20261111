from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from agent_ahd.core.eoh_timeout import execute_candidate_with_timeout
from agent_ahd.evaluators.tsp_gls_evaluator import (
    ENTRY_CONTRACT,
    InvalidRouteError,
    route_cost,
    validate_route,
)
from agent_ahd.problems.base import EvaluationBudget, EvaluationResult


CONTRACT_ID = "tsp_gls_generated_holdout_route_cost_v1"
SIZES = (50, 100, 150, 200, 300)
FAMILIES = ("uniform", "clustered", "grid_jitter", "anisotropic")
REPLICATES = 3
SOLVER_SEEDS = (2026, 2027)


def holdout_instance_ids() -> tuple[str, ...]:
    return tuple(
        f"{family}_n{size}_r{replicate}"
        for size in SIZES
        for family in FAMILIES
        for replicate in range(REPLICATES)
    )


def instance_metadata() -> dict[str, dict]:
    return {
        instance_id: {
            "dimension": _parse_instance_id(instance_id)[1],
            "family": _parse_instance_id(instance_id)[0],
            "replicate": _parse_instance_id(instance_id)[2],
        }
        for instance_id in holdout_instance_ids()
    }


def generate_distance_matrix(instance_id: str) -> np.ndarray:
    family, size, _replicate = _parse_instance_id(instance_id)
    seed_bytes = hashlib.sha256(instance_id.encode("ascii")).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "big"))
    if family == "uniform":
        coordinates = rng.uniform(0.0, 10_000.0, size=(size, 2))
    elif family == "clustered":
        centers = rng.uniform(1_000.0, 9_000.0, size=(5, 2))
        assignments = rng.integers(0, len(centers), size=size)
        coordinates = centers[assignments] + rng.normal(
            0.0,
            450.0,
            size=(size, 2),
        )
        coordinates = np.clip(coordinates, 0.0, 10_000.0)
    elif family == "grid_jitter":
        width = math.ceil(math.sqrt(size))
        grid = np.asarray(
            [(row, column) for row in range(width) for column in range(width)],
            dtype=float,
        )[:size]
        coordinates = grid * (10_000.0 / max(width - 1, 1))
        coordinates += rng.normal(0.0, 80.0, size=(size, 2))
    elif family == "anisotropic":
        coordinates = np.column_stack(
            (
                rng.uniform(0.0, 10_000.0, size=size),
                rng.uniform(0.0, 2_000.0, size=size),
            )
        )
    else:
        raise ValueError(f"unknown generated holdout family: {family}")
    deltas = coordinates[:, None, :] - coordinates[None, :, :]
    return np.floor(np.sqrt(np.sum(deltas * deltas, axis=2)) + 0.5)


def distance_matrix_sha256(instance_id: str) -> str:
    matrix = np.asarray(generate_distance_matrix(instance_id), dtype="<f8")
    return hashlib.sha256(matrix.tobytes(order="C")).hexdigest()


def evaluate_candidate_file(
    candidate_id: str,
    candidate_path: str | Path,
    budget: EvaluationBudget,
    *,
    candidate_timeout: float,
    split: str = "validation",
    instance_ids: Iterable[str] = (),
    data_path: str | Path | None = None,
    collect_diagnostics: bool = False,
) -> EvaluationResult:
    if data_path is not None:
        raise ValueError("generated holdout does not read an external dataset")
    requested_ids = tuple(instance_ids)
    if not requested_ids:
        requested_ids = holdout_instance_ids()
    if budget.n_instances != len(requested_ids):
        raise ValueError("holdout instance count does not match evaluation budget")
    instances = [
        generate_distance_matrix(instance_id) for instance_id in requested_ids
    ]
    start = time.monotonic()
    execution = execute_candidate_with_timeout(
        candidate_id=candidate_id,
        candidate_path=candidate_path,
        instances=instances,
        budget=budget,
        timeout=candidate_timeout,
        entry_contract=ENTRY_CONTRACT,
        collect_diagnostics=collect_diagnostics,
    )
    if not execution.valid or execution.routes_by_seed is None:
        return EvaluationResult(
            candidate_id=candidate_id,
            valid=False,
            score=None,
            gap_unit="not_applicable",
            runtime_sec=execution.runtime_sec,
            contract_id=CONTRACT_ID,
            error_type=execution.error_type,
            error_message=execution.error_message,
            objective_name="route_cost",
            objective_unit="TSPLIB_EUC_2D_distance",
            timeout_timing=(
                dict(execution.timeout_timing)
                if execution.timeout_timing is not None
                else None
            ),
        )
    try:
        objective_matrix = [
            [
                route_cost(matrix, validate_route(route, len(matrix)))
                for matrix, route in zip(instances, routes)
            ]
            for routes in execution.routes_by_seed
        ]
    except (InvalidRouteError, ValueError) as exc:
        return EvaluationResult(
            candidate_id=candidate_id,
            valid=False,
            score=None,
            gap_unit="not_applicable",
            runtime_sec=time.monotonic() - start,
            contract_id=CONTRACT_ID,
            error_type="invalid_route",
            error_message=str(exc),
            objective_name="route_cost",
            objective_unit="TSPLIB_EUC_2D_distance",
        )
    if any(len(row) != len(requested_ids) for row in objective_matrix):
        raise ValueError("candidate returned the wrong number of routes")
    per_instance = np.mean(np.asarray(objective_matrix), axis=0).tolist()
    return EvaluationResult(
        candidate_id=candidate_id,
        valid=True,
        score=float(np.mean(objective_matrix)),
        gap_unit="not_applicable",
        runtime_sec=time.monotonic() - start,
        contract_id=CONTRACT_ID,
        split=split,
        seeds=list(execution.seeds or budget.resolved_seeds),
        instance_ids=list(requested_ids),
        runtime_matrix=execution.runtime_matrix,
        termination_matrix=execution.termination_matrix,
        diagnostics_matrix=execution.diagnostics_matrix,
        objective_name="route_cost",
        objective_unit="TSPLIB_EUC_2D_distance",
        per_instance_objectives=per_instance,
        objective_matrix=objective_matrix,
    )


def _parse_instance_id(instance_id: str) -> tuple[str, int, int]:
    try:
        family, size_token, replicate_token = instance_id.rsplit("_", 2)
        size = int(size_token.removeprefix("n"))
        replicate = int(replicate_token.removeprefix("r"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid generated holdout id: {instance_id}") from exc
    if (
        family not in FAMILIES
        or size not in SIZES
        or not 0 <= replicate < REPLICATES
    ):
        raise ValueError(f"unknown generated holdout id: {instance_id}")
    return family, size, replicate
