"""Offline replay of the 20 complete solvers from the two weak-start CEF searches."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from cef.config import file_hash, load_json
from cef.parallel import completed_tasks
from cef.patch import check_source
from cef.runner import Runner, deadline_exceeded
from cef.tasks import TaskAdapter


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "experiments/pab_common_start"
RUNS = {
    "2025": "tsp_s2025_20261031_003524_554089",
    "2026": "tsp_s2026_20261031_111430_054663",
}
OUT = ROOT / "diagnostics/tsp_weak_start_history"
SEED, SECONDS, MEMORY_MB, COMPLETION_WAIT = 2025, 60, 1024, 5
TIE_PCT = 1e-10


class LengthAdapter(TaskAdapter):
    def score(self, instance, solution):
        return self.objective(instance, solution), None


def load_history():
    history = []
    seed_hash = file_hash(ROOT / "cef/seeds/tsp.py")
    for search_seed, name in RUNS.items():
        search = RAW / name / "search"
        candidates, measurements = {}, {}
        with (search / "facts.jsonl").open(encoding="utf-8-sig") as stream:
            for line in stream:
                event = json.loads(line)
                data = event["data"]
                if event["kind"] == "candidate":
                    candidates[data["candidate_id"]] = data
                elif event["kind"] == "measurement":
                    measurements[data["candidate_id"]] = data
        result = load_json(search / "result.json")
        winner = result["best"]
        if (result["status"] != "finished" or candidates["seed"]["source_hash"] != seed_hash
                or winner["source_hash"] != candidates[winner["candidate_id"]]["source_hash"]):
            raise ValueError(f"Unexpected start or final winner in {name}")
        rows = []
        for candidate_id, candidate in candidates.items():
            if candidate.get("variant") != "PAB":
                continue
            sha = candidate["source_hash"]
            path = search / "sources" / f"{sha}.py"
            score = measurements[candidate_id]
            if not score["valid"] or not math.isfinite(score["fitness"]) or file_hash(path) != sha:
                raise ValueError(f"Invalid historical measurement or source for {name}/{candidate_id}")
            source = path.read_text(encoding="utf-8-sig")
            check_source(source)
            rows.append(dict(candidate_id=candidate_id, source_hash=sha, source=source,
                             training_gap_pct=score["fitness"], parent=candidate["parent_id"]))
        if len(rows) != 10 or winner["candidate_id"] not in {row["candidate_id"] for row in rows}:
            raise ValueError(f"Expected ten complete PAB candidates and their winner in {name}")
        history.append(dict(search_seed=search_seed, run=name, candidates=rows,
                            winner=winner["candidate_id"], start_sha256=seed_hash))
    return history


def prepare_cases():
    panels = {}
    for panel, offset in (("screen", 0), ("confirm", 100)):
        cases = []
        for i in range(6):
            seed = 2026112300 + offset + i
            rng = np.random.default_rng(seed)
            family = "uniform" if i < 3 else "clustered"
            if family == "uniform":
                xy = rng.random((1000, 2))
            else:
                centers = rng.uniform(0.15, 0.85, (10, 2))
                xy = (centers.repeat(100, axis=0) + rng.normal(0, 0.025, (1000, 2))) % 1
            if len(np.unique(xy, axis=0)) != 1000:
                raise ValueError(f"Duplicate cities for instance seed {seed}")
            delta = xy[:, None, :] - xy[None, :, :]
            matrix = np.sqrt(np.square(delta).sum(axis=2))
            cases.append(dict(case_id=f"{panel}_{i + 1}", family=family, generation_seed=seed,
                              matrix_sha256=hashlib.sha256(matrix.tobytes()).hexdigest(),
                              instance={"distance_matrix": matrix.tolist()}))
        panels[panel] = cases
    return panels


def compare(records, champion):
    differences = []
    for result, base in zip(records, champion, strict=True):
        if result["valid"] and base["valid"]:
            differences.append(100 * (result["objective"] / base["objective"] - 1))
        else:
            differences.append(None)
    paired = [value for value in differences if value is not None]
    return dict(paired=len(paired), total=len(differences),
                mean_relative_pct=statistics.fmean(paired) if paired and len(paired) == len(differences) else None,
                wins=sum(value < -TIE_PCT for value in paired),
                ties=sum(abs(value) <= TIE_PCT for value in paired),
                losses=sum(value > TIE_PCT for value in paired),
                case_relative_pct=differences)


def select_challenger(records, winner):
    scores = {candidate: compare(results, records[winner])["mean_relative_pct"]
              for candidate, results in records.items() if candidate != winner}
    better = [candidate for candidate, score in scores.items() if score is not None and score < -TIE_PCT]
    return min(better, key=scores.__getitem__) if better else None


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8", newline="\n")
    temporary.replace(path)


@contextmanager
def run_lock(folder):
    # Windows releases the byte lock even if a user closes the console.
    with (folder / "run.lock").open("a+b") as stream:
        if sys.platform == "win32":
            import msvcrt
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"An evaluation is already using {folder}") from exc
        yield


def power_limits():
    if sys.platform != "win32":
        return None
    output = subprocess.check_output(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PROCESSOR", "PROCTHROTTLEMAX"])
    limits = re.findall(rb"0x([0-9a-fA-F]{8})", output)[-2:]
    if len(limits) != 2:
        raise ValueError("Could not read Windows maximum processor state")
    return [int(limit, 16) for limit in limits]


def without(record, key):
    return {name: value for name, value in record.items() if name != key}


def evaluate(history, panels, workers):
    OUT.mkdir(parents=True, exist_ok=True)
    with run_lock(OUT):
        protocol = dict(
            runs=[{**run, "candidates": [without(row, "source") for row in run["candidates"]]}
                  for run in history],
            panels={label: [without(case, "instance") for case in cases] for label, cases in panels.items()},
            solver_seed=SEED, seconds=SECONDS, workers=workers, memory_mb=MEMORY_MB,
            completion_wait_s=COMPLETION_WAIT, cpu_max_ac_dc=power_limits(),
            runtime=dict(python=sys.version, numpy=np.__version__, logical_cpus=os.cpu_count()),
            script_hash=file_hash(__file__),
            metric="Mean per-case length difference (%) relative to the originally selected solver of the same run.",
            confirmation_rule="Best complete screening challenger with shorter mean relative length, if any, "
                              "tested against its original winner on six separate cases. No partial ranking.",
        )
        freeze = OUT / "protocol.json"
        if freeze.exists() and load_json(freeze) != protocol:
            raise ValueError(f"Settings differ from {freeze}. Resume with the same settings and CPU power limits.")
        if not freeze.exists():
            write_json(freeze, protocol)
        (OUT / "cases").mkdir(exist_ok=True)
        adapter = LengthAdapter("tsp")
        runner = Runner(SECONDS, MEMORY_MB, completion_wait_s=COMPLETION_WAIT)
        records = {}

        def run_case(job):
            search_seed, row, case = job
            key = (search_seed, row["candidate_id"], case["case_id"])
            identity = dict(search_seed=search_seed, candidate_id=key[1], case_id=key[2],
                            source_hash=row["source_hash"], matrix_sha256=case["matrix_sha256"],
                            seed=SEED)
            target = OUT / "cases" / ("_".join(key).replace(":", "_") + ".json")
            cached = target.exists()
            if cached:
                result = load_json(target)
                if any(result.get(name) != value for name, value in identity.items()):
                    raise ValueError(f"Saved record differs from current inputs: {target}")
                if result["valid"]:
                    objective, _ = adapter.score(case["instance"], result["solution"])
                    if objective != result["objective"] or deadline_exceeded(result["elapsed"], SECONDS):
                        raise ValueError(f"Saved route or timing does not match: {target}")
            else:
                result = runner.case(row["source"], adapter, case["instance"], SEED)
                result.update(identity)
                write_json(target, result)
            return key, result, cached

        def run_panel(label, entrants):
            jobs = [(seed, row, case) for case in panels[label] for seed, row in entrants]
            if not jobs:
                return
            print(f"{label} | 0/{len(jobs)} | workers={workers}", flush=True)
            for i, (_, (key, result, cached)) in enumerate(completed_tasks(jobs, run_case, workers), 1):
                records[key] = result
                status = f"length={result['objective']:.8f}" if result["valid"] else result["error"]
                print(f"{label} | {i}/{len(jobs)} | {' '.join(key)} | {status}"
                      f"{' | saved' if cached else ''}", flush=True)

        def get_panel(label, seed, candidate):
            return [records[seed, candidate, case["case_id"]] for case in panels[label]]

        run_panel("screen", [(run["search_seed"], row) for run in history for row in run["candidates"]])
        report, finalists = [], []
        for run in history:
            seed, winner = run["search_seed"], run["winner"]
            screening = {row["candidate_id"]: get_panel("screen", seed, row["candidate_id"])
                         for row in run["candidates"]}
            challenger = select_challenger(screening, winner)
            comparison = [dict(**without(row, "source"), historical_winner=row["candidate_id"] == winner,
                               **compare(screening[row["candidate_id"]], screening[winner]))
                          for row in run["candidates"]]
            report.append(dict(search_seed=seed, winner=winner, challenger=challenger,
                               screening=comparison, confirmation=None))
            if challenger is not None:
                finalists.extend((seed, row) for row in run["candidates"]
                                 if row["candidate_id"] in (winner, challenger))
        write_json(OUT / "screening.json", report)
        run_panel("confirm", finalists)
        for row in report:
            seed, winner, challenger = row["search_seed"], row["winner"], row["challenger"]
            if challenger:
                row["confirmation"] = compare(get_panel("confirm", seed, challenger),
                                              get_panel("confirm", seed, winner))
                print(f"{seed} | {challenger} vs {winner} | confirm={row['confirmation']}", flush=True)
            else:
                winner_valid = next(item["paired"] for item in row["screening"] if item["historical_winner"])
                message = "no better complete challenger on screening cases" if winner_valid == 6 else "screening incomplete for historical winner"
                print(f"{seed} | {message}", flush=True)
        write_json(OUT / "summary.json", report)
        target = OUT / "results.csv"
        temporary = target.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            fields = ["search_seed", "candidate_id", "case_id", "valid", "objective", "elapsed", "error",
                      "source_hash", "matrix_sha256", "seed"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(records[key] for key in sorted(records))
        temporary.replace(target)
    print(f"Results: {OUT / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="verify the archives and diagnostic inputs")
    modes.add_argument("--smoke", action="store_true", help="test the runner with five seconds per solver")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    history, panels = load_history(), prepare_cases()
    if args.check:
        print(f"OK | {sum(len(run['candidates']) for run in history)} candidates | "
              f"6 screening + 6 confirmation cases | 1000 cities | {SECONDS}s | workers={args.workers}")
    elif args.smoke:
        instance = panels["screen"][0]["instance"]
        adapter = LengthAdapter("tsp")
        runner = Runner(5, MEMORY_MB, completion_wait_s=COMPLETION_WAIT)
        for run in history:
            source = next(row["source"] for row in run["candidates"] if row["candidate_id"] == run["winner"])
            record = runner.case(source, adapter, instance, SEED)
            if not record["valid"]:
                raise RuntimeError(f"Smoke {run['search_seed']} failed: {record['error']}")
            print(f"Smoke {run['search_seed']} | valid route | length={record['objective']:.8f}")
    else:
        evaluate(history, panels, args.workers)


if __name__ == "__main__":
    main()

