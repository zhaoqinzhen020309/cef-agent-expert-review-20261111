"""Deterministic evaluation of versioned, content-addressed task manifests.

The solver sees only instance inputs, never reference costs or file locations.
Every candidate runs in a fresh process with the existing parent-owned deadline.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time

import numpy as np

from agent_ahd.core.eoh_timeout import execute_candidate_with_timeout, _normalize_route, _normalize_routes
from agent_ahd.problems.base import EntryContract, EvaluationResult, LazyInstance


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metric_contract(data):
    metric = data.get("metric", {"name": "optimality_gap", "unit": "percent",
                                 "aggregation": "mean", "direction": "minimize"})
    if (not isinstance(metric, dict) or set(metric) != {"name", "unit", "aggregation", "direction"}
            or metric["name"] not in {"optimality_gap", "makespan", "route_cost"}
            or not isinstance(metric["unit"], str) or not metric["unit"]
            or metric["aggregation"] != "mean" or metric["direction"] != "minimize"):
        raise ValueError("unsupported metric contract")
    if (metric["name"] == "optimality_gap") != (metric["unit"] == "percent"):
        raise ValueError("metric units do not match the declared objective")
    return dict(metric)


def read_manifest(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    metric = metric_contract(data)
    if data.get("schema") != "task_dataset_v1" or not data.get("instances"):
        raise ValueError("empty or unsupported dataset manifest")
    ids = [r["id"] for r in data["instances"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate manifest identifiers")
    for row in data["instances"]:
        if metric["name"] == "optimality_gap":
            if row["reference_kind"] not in {"optimal", "best_known"}:
                raise ValueError("references must declare optimal or best_known provenance")
            if not np.isfinite(row["reference"]) or row["reference"] <= 0:
                raise ValueError("reference objective must be finite and positive")
        elif metric["name"] != ("makespan" if data["kind"] == "fssp" else "route_cost"):
            raise ValueError("raw metric does not match the task objective")
        if len(row["sha256"]) != 64 or not row.get("source") or not row.get("family"):
            raise ValueError("instance hash, provenance, and family are required")
    return data


def _load_inputs(path, ids, *, max_workers=1):
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    path = Path(path).resolve()
    manifest = read_manifest(path)
    rows = {r["id"]: r for r in manifest["instances"]}
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(rows):
        raise ValueError("evaluation contains empty, duplicate, or unknown identifiers")
    def check_source(identifier):
        record = rows[identifier]
        source = (path.parent / record["path"]).resolve()
        if sha256_file(source) != record["sha256"]:
            raise ValueError(f"instance content hash changed: {identifier}")
        return source

    if max_workers == 1:
        sources = list(map(check_source, ids))
    else:
        # map preserves error and instance order. Finish this pool before solving;
        # per-use hash checks and materialization remain in the solver worker.
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            sources = list(pool.map(check_source, ids))
    inputs, selected = [], []
    for identifier, source in zip(ids, sources):
        record = rows[identifier]
        inputs.append(LazyInstance(load_instance, str(source), record, manifest["kind"]))
        selected.append(record)
    return manifest, inputs, selected


def load_instance(source, record, kind):
        # Check again in the worker and when scoring to reject mutation between
        # preflight and execution. File bytes never come from candidate output.
        if sha256_file(source) != record["sha256"]:
            raise ValueError(f"instance content hash changed: {record['id']}")
        with np.load(source, allow_pickle=False) as payload:
            if kind in {"tsp_gls", "tsp_constructive", "cvrp"}:
                matrix = np.asarray(payload["distance_matrix"], dtype=np.float64)
                if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) < 2:
                    raise ValueError("distance matrix must be square with at least two nodes")
                if not np.all(np.isfinite(matrix)) or np.any(matrix < 0) or not np.allclose(matrix, matrix.T):
                    raise ValueError("only finite, nonnegative, symmetric distances are supported")
                item = matrix
                if kind == "cvrp":
                    demands = np.asarray(payload["demands"], dtype=np.float64)
                    capacity = float(payload["capacity"])
                    if (demands.shape != (len(matrix),) or not np.isfinite(capacity) or capacity <= 0
                            or not np.all(np.isfinite(demands)) or np.any(demands < 0)
                            or demands[0] != 0 or np.any(demands > capacity)):
                        raise ValueError("invalid capacity or demands")
                    item = {"distance_matrix": matrix, "demands": demands, "capacity": capacity}
            elif kind == "fssp":
                item = np.asarray(payload["processing_times"], dtype=np.float64)
                if item.ndim != 2 or min(item.shape) < 1 or not np.all(np.isfinite(item)) or np.any(item < 0):
                    raise ValueError("processing times must be finite nonnegative jobs x machines")
            else:
                raise ValueError("supply an evaluator plugin for this task kind")
        return item


def objective(kind, instance, solution):
    if kind == "cvrp":
        matrix, demands, capacity = instance["distance_matrix"], instance["demands"], instance["capacity"]
        routes = _normalize_routes(solution, node_count=len(matrix))
        cost = 0.0
        for route_index, route in enumerate(routes):
            load = float(sum(demands[node] for node in route))
            if load > capacity + 1e-9:
                raise ValueError(f"CVRP capacity constraint violated: route_index={route_index}, "
                                 f"customers={len(route)}, load={load:g}, capacity={capacity:g}, "
                                 f"excess={load - capacity:g}; recompute affected route loads after each move")
            closed = [0, *route, 0]
            cost += sum(matrix[a, b] for a, b in zip(closed, closed[1:]))
        return float(cost)
    route = _normalize_route(solution, node_count=len(instance))
    if kind == "fssp":
        # O(jobs * machines) time and O(machines) auxiliary memory.
        completion = np.zeros(instance.shape[1])
        for job in route:
            previous = 0.0
            for machine, duration in enumerate(instance[job]):
                previous = max(previous, completion[machine]) + duration
                completion[machine] = previous
        return float(completion[-1])
    return float(sum(instance[a, b] for a, b in zip(route, route[1:] + route[:1])))


def evaluate_candidate_file(candidate_id, candidate_path, budget, *, candidate_timeout,
                            split="train", instance_ids=(), data_path=None, collect_diagnostics=False):
    manifest = read_manifest(data_path)
    ids = tuple(instance_ids or [r["id"] for r in manifest["instances"]][:budget.n_instances])
    loaded = _load_inputs(data_path, ids)
    return _evaluate_loaded(candidate_id, candidate_path, budget, candidate_timeout, split, loaded, collect_diagnostics)


def _evaluate_loaded(candidate_id, candidate_path, budget, timeout, split, loaded, diagnostics):
    manifest, inputs, rows = loaded
    metric = metric_contract(manifest)
    if manifest["split"] != split:
        raise ValueError("evaluation split does not match manifest")
    entry = dict(manifest["entry_contract"])
    entry["parameters"] = tuple(entry["parameters"])
    execution = execute_candidate_with_timeout(
        candidate_id=candidate_id, candidate_path=candidate_path, instances=inputs,
        budget=budget, timeout=timeout, entry_contract=EntryContract(**entry),
        collect_diagnostics=False,  # Existing AST counters describe GLS only.
    )
    base = dict(candidate_id=candidate_id, gap_unit="percent" if metric["name"] == "optimality_gap" else "not_applicable",
                metric_name=metric["name"], metric_unit=metric["unit"], runtime_sec=execution.runtime_sec,
                contract_id=manifest["contract_id"], split=split, seeds=list(budget.resolved_seeds),
                instance_ids=[r["id"] for r in rows], runtime_matrix=execution.runtime_matrix,
                termination_matrix=execution.termination_matrix, timeout_timing=execution.timeout_timing)
    if not execution.valid:
        return EvaluationResult(valid=False, score=None, error_type=execution.error_type,
                                error_message=execution.error_message, **base)
    try:
        solutions = execution.routes_by_seed
        if len(solutions) != len(budget.resolved_seeds) or any(len(row) != len(inputs) for row in solutions):
            raise ValueError("incomplete solution matrix")
        costs = np.empty((len(solutions), len(inputs)))
        for index, reference in enumerate(inputs):
            item = reference.materialize()
            for seed_index, row in enumerate(solutions):
                costs[seed_index, index] = objective(manifest["kind"], item, row[index])
        if costs.shape != (len(budget.resolved_seeds), len(inputs)) or not np.all(np.isfinite(costs)):
            raise ValueError("incomplete or nonfinite objective matrix")
        if metric["name"] != "optimality_gap":
            return EvaluationResult(valid=True, score=float(costs.mean()), objective_matrix=costs.tolist(),
                per_instance_objectives=costs.mean(axis=0).tolist(), objective_name=metric["name"],
                objective_unit=metric["unit"], **base)
        gaps = 100.0 * (costs / np.asarray([r["reference"] for r in rows]) - 1.0)
        for index, row in enumerate(rows):
            if row["reference_kind"] == "optimal" and np.any(gaps[:, index] < -1e-7):
                raise ValueError("objective is below certified optimum; check distance/reference semantics")
        # Negative gaps against BKS are valid and must not be silently clipped.
        return EvaluationResult(valid=True, score=float(gaps.mean()), instance_gaps=gaps.mean(axis=0).tolist(),
                                gap_matrix=gaps.tolist(), objective_matrix=costs.tolist(),
                                per_instance_objectives=costs.mean(axis=0).tolist(),
                                objective_name="makespan" if manifest["kind"] == "fssp" else "route_cost",
                                objective_unit="cost", **base)
    except (ValueError, TypeError) as exc:
        return EvaluationResult(valid=False, score=None, error_type="invalid_solution", error_message=str(exc), **base)


def evaluate_task_batch(tasks, *, max_workers, per_candidate_timeout=None):
    tasks = list(tasks)
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    cache = {}
    for task in tasks:
        key = (task.data_path, task.instance_ids)
        if key not in cache:
            cache[key] = _load_inputs(task.data_path, task.instance_ids, max_workers=max_workers)

    def run(task):
        timeout = per_candidate_timeout or (task.budget.time_limit * len(task.instance_ids) * len(task.budget.resolved_seeds) + 30)
        return _evaluate_loaded(task.candidate_id, task.candidate_path, task.budget, timeout, task.split,
                                cache[(task.data_path, task.instance_ids)], task.collect_diagnostics)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(run, tasks))
