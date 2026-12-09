from __future__ import annotations

import json
from pathlib import Path

from agent_ahd.evaluators.tsp_gls_evaluator import evaluate_candidate_on_instances
from agent_ahd.evaluators.tsplib_protocol import load_tsplib_instance
from agent_ahd.problems.base import EvaluationBudget, EvaluationResult


def evaluate_frozen_candidate(
    *,
    candidate_id: str,
    candidate_path: str | Path,
    budget: EvaluationBudget,
    manifest_path: str | Path,
    data_path: str | Path,
    candidate_timeout: float,
) -> EvaluationResult:
    manifest_file = Path(manifest_path).resolve()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    records = list(manifest["instances"])
    if budget.n_instances < len(records):
        records = records[: budget.n_instances]
    data_root = Path(data_path).resolve()
    names = [str(record["name"]) for record in records]
    matrices = [load_tsplib_instance(data_root / name)[0] for name in names]
    optima = [float(record["optimum"]) for record in records]
    return evaluate_candidate_on_instances(
        candidate_id=candidate_id,
        candidate_path=candidate_path,
        instances=matrices,
        opt_costs=optima,
        instance_ids=names,
        budget=budget,
        candidate_timeout=candidate_timeout,
        split="blind",
    )
