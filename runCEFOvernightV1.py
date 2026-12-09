"""Manual entry point for the four-stage CEF TSP comparison."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import signal
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "experiments" / "cef_v1_trial"
ENTRY = Path(__file__).resolve()
PROFILE = {"protocol": "cef_overnight_v1", "seed": 2025, "workers": 8, "rounds": 4,
           "seconds": 60, "mode": "scale_balanced"}
STAGES = {
    1: ("", "Shared R1 | build_trial, run_folder"),
    2: ("dyn", "dyn R2-R4 | prepare_branch(dynamic), schedule(4), run_folder"),
    3: ("fix", "fix R2-R4 | prepare_branch(fixed), schedule(4), run_folder"),
    4: ("external", "TSPLIB60 | round_benchmark.evaluate_snapshot per distinct source hash"),
}
BENCHMARK_PHASES = (("shared", "", (1,)), ("dyn", "dyn", (2, 3, 4)), ("fix", "fix", (2, 3, 4)))
MARKER = "overnight_v1.json"
PAUSE = "overnight.pause"
THINKING_MODES = ("high", "low", "off")


def algorithm_sampling(thinking):
    if thinking == "off":
        return {"thinking": {"type": "disabled"}}
    return {"thinking": {"type": "enabled"}, "reasoning_effort": thinking}


def frozen_profile(thinking):
    return PROFILE if thinking == "high" else dict(PROFILE, algorithm_thinking=thinking)


def selected_thinking(folder, requested=None):
    if not folder.exists():
        return requested or "high"
    marker = folder / MARKER
    profile = json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    thinking = profile.get("algorithm_thinking", "high")
    if thinking not in THINKING_MODES or profile != frozen_profile(thinking):
        raise ValueError(f"Not an overnight v1 run: {folder}")
    if requested is not None and requested != thinking:
        raise ValueError(f"Algorithm thinking is frozen as {thinking}; choose a new run directory to change it.")
    return thinking


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--step", type=int, choices=tuple(STAGES), help="run one stage; omit to run all four")
    cli.add_argument("--run-dir", type=Path, help="run directory under experiments/cef_v1_trial")
    cli.add_argument("--dry-run", action="store_true", help="print and validate the plan without creating files")
    cli.add_argument("--algorithm-thinking", choices=THINKING_MODES,
                     help="DeepSeek algorithm Agent reasoning for a new run (default: high)")
    cli.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    return cli


def run_path(value):
    output = OUTPUT.resolve()
    if output != OUTPUT.absolute() or output.parent != (ROOT / "experiments").resolve():
        raise ValueError("The overnight output must be a dedicated, non-linked directory.")
    if value is None:
        value = output / f's{PROFILE["seed"]}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    resolved = value.resolve()
    if resolved.parent != output:
        raise ValueError(f"--run-dir must be an immediate child of {output}")
    for name in ("dyn", "fix", "search", "external", "inputs", "preflight", "worker_control", "overnight.log"):
        if (resolved / name).resolve() != resolved / name:
            raise ValueError(f"Linked run path is forbidden: {resolved / name}")
    return resolved


def worker_command(folder, step):
    return [sys.executable, "-B", "-u", "-X", "utf8", str(ENTRY),
            "--_worker", "--step", str(step), "--run-dir", str(folder)]


def dry_run(folder, steps, thinking="high"):
    print(f"Run: {folder}", flush=True)
    print(f"deepseek-flash | algorithm thinking={thinking} | data thinking=disabled | seed=2025 "
          "| workers=8 | 60s/case | training=64+64 | scale_balanced (0.015pp) "
          "| complete solver | paired evidence >=4 | IPC grace=3s")
    for step in steps:
        command = worker_command(folder, step)
        worker_args = parser().parse_args(command[6:])
        assert (worker_args._worker, worker_args.step, worker_args.run_dir) == (True, step, folder)
        child, label = STAGES[step]
        print(f"Step {step} | {label} | {folder / child}")
        print(subprocess.list2cmdline(command))
    return 0


def run_rounds(folder):
    from cef.store import Archive

    return Archive(folder / "search", read_only=True).of("round_complete")


def verify_profile(config, test, folder, thinking="high"):
    training = config["data_manifest"]["train"]
    data_settings = config["alternating_data_config"]
    algorithm = config["model_sampling"]
    if (
        Path(config["run_dir"]).resolve() != folder / "search"
        or config["model_snapshot"] != "deepseek-flash" or data_settings["model"] != "deepseek-flash"
        or algorithm != algorithm_sampling(thinking)
        or data_settings["thinking"] is not False
        or set(config["evaluation_seed_manifest"].values()) != {PROFILE["seed"]}
        or set(test["evaluation_seeds"].values()) != {PROFILE["seed"]}
        or config["evaluation_workers"] != PROFILE["workers"]
        or config["solver_time_limit_s"] != PROFILE["seconds"]
        or len(training) != 128 or any(row.get("n_cities", 100) != 100 for row in training[:64])
        or data_settings["instances"] != 64 or len(test["instances"]) != 60
        or config["finalization_selection"] != {"mode": PROFILE["mode"], "fixed64_tolerance_pp": .015}
        or not config.get("solver_submission_v1") or not config.get("require_paired_evidence")
        or config.get("min_paired_cases") != 4 or config.get("evaluate_each_round")
    ):
        raise ValueError(f"Frozen configuration differs from the overnight v1 profile: {folder}")


def shared_config(folder, thinking="high"):
    from cef.config import load_json, validate
    from cef.data import receipt
    from cef.integrated_data import save_json
    from runCEFTSPDataTrial import build_trial

    search, external = folder / "search_config.json", folder / "test_config.json"
    if not (search.is_file() and external.is_file()):
        config, test = build_trial(folder, PROFILE["workers"], input_root=folder / "inputs",
                                   selection_mode=PROFILE["mode"])
        config["model_sampling"] = algorithm_sampling(thinking)
        preflight_root = folder / "preflight"
        config["connectivity_receipt"] = str(preflight_root / "receipt.json")
        config["preflight_dir"] = str(preflight_root)
        config["tsp_data_trial"]["rounds"] = PROFILE["rounds"]
        config["implementation_source_manifest"].append(receipt(ENTRY))
        verify_profile(config, test, folder, thinking)
        save_json(search, config)
        save_json(external, test)
    config, test = validate(load_json(search)), load_json(external)
    verify_profile(config, test, folder, thinking)
    return config, test


def require_preflight(folder, config):
    import os

    from cef.cli import load_env
    from cef.config import load_json
    from cef.integrated_data import save_json
    from cef.preflight import preflight, receipt_matches
    from scripts.cef_alternating_launcher import API_KEY_ENV, ENV_FILE, matching_receipt

    load_env(ENV_FILE if ENV_FILE.is_file() else None)
    if not os.environ.get(API_KEY_ENV):
        raise ValueError(f"Missing API authentication: {API_KEY_ENV}")
    if matching_receipt(config) or paused(folder):
        return
    root = folder / "preflight"
    for path in sorted(root.glob("attempt_*/receipt.json"), reverse=True):
        result = load_json(path)
        if receipt_matches(config, result):
            save_json(root / "receipt.json", result)
            return
    attempt = root / f"attempt_{datetime.now():%Y%m%d_%H%M%S_%f}"
    print(f"Native code preflight: {attempt}", flush=True)
    result = preflight(dict(config, preflight_dir=str(attempt)))
    if not receipt_matches(config, result):
        raise RuntimeError(f"Preflight failed ({result.get('error', 'invalid receipt')}); evidence: {attempt}")
    save_json(root / "receipt.json", result)


def paused(folder):
    return (folder / PAUSE).exists()


def train(folder, config, test, target):
    from cef_log_output import RunLog
    from scripts.cef_alternating_launcher import run_folder

    with RunLog(folder):
        result = run_folder(config, test, folder, resume=True, clear_pause=False)
    if len(run_rounds(folder)) != target:
        raise RuntimeError(f"Training stopped before R{target}: {result.get('reason', result['status'])}")


def train_step(folder, step, thinking="high"):
    from cef.store import Archive
    from runCEFTSPDataBatch import prepare_branch, schedule

    child = folder / STAGES[step][0]
    target = 1 if step == 1 else PROFILE["rounds"]
    if [item["round"] for item in run_rounds(child)] == list(range(1, target + 1)):
        print(f"Step {step} already complete | {child}", flush=True)
        return 0
    if step == 1:
        config, test = shared_config(folder, thinking)
        require_preflight(folder, config)
        if paused(folder):
            return 130
        archive = Archive(folder / "search")
        if not archive.of("manifest"):
            archive.add("manifest", config)
    else:
        arm = "dynamic" if step == 2 else "fixed"
        child, config, test = prepare_branch(folder, arm)
        verify_profile(config, test, child, thinking)
        if not paused(folder):
            schedule(child, target)
    if paused(folder):
        return 130
    try:
        train(child, config, test, target)
    except RuntimeError:
        if not paused(folder):
            raise
    return 130 if paused(folder) else 0


def benchmark_plan(folder, phases=BENCHMARK_PHASES):
    from cef.store import Archive

    plan, sources = [], {}
    for name, child, expected in phases:
        archive = Archive(folder / child / "search", read_only=True)
        records = archive.of("round_complete")
        if [item["round"] for item in records] != list(range(1, expected[-1] + 1)):
            raise ValueError(f"Complete training for {name} through R{expected[-1]} first.")
        registered = {item["candidate_id"]: item["source_hash"] for item in archive.of("candidate")}
        events = archive.of("contrast")
        for epoch in (item for item in records if item["round"] in expected):
            matching = [event for event in events
                        if event["tested_conditions"]["config_hash"] == epoch["evaluation_hash"]
                        and "solver" in event["variant_ids"]]
            if len(matching) != 1:
                raise ValueError(f"Expected one formal solver for {name} R{epoch['round']}")
            event = matching[0]
            candidate = {"candidate_id": event["variant_ids"]["solver"],
                         "source_hash": event["source_hashes"]["solver"]}
            incumbent = {key: epoch["winner"][key] for key in ("candidate_id", "source_hash")}
            for role in (candidate, incumbent):
                source_hash = role["source_hash"]
                if registered.get(role["candidate_id"]) != source_hash:
                    raise ValueError(f"Incorrect archived source identity: {role['candidate_id']}")
                if source_hash not in sources:
                    sources[source_hash] = archive.read_source(source_hash)
            plan.append(dict(arm=name, round=epoch["round"], candidate=candidate, incumbent=incumbent))
    return plan, sources


def benchmark_metrics(result, test):
    sizes = {row["id"]: row["n"] for row in test["instances"]}
    groups = {"<200": [], "200-499": [], "500-999": [], ">=1000": []}
    for case in result["cases"]:
        size = sizes[case["instance_id"]]
        bucket = "<200" if size < 200 else "200-499" if size < 500 else "500-999" if size < 1000 else ">=1000"
        groups[bucket].append(case["gap_pct"])
    metrics = {}
    for label, gaps in groups.items():
        valid = sum(gap is not None for gap in gaps)
        metrics[label] = dict(count=len(gaps), valid_count=valid,
                              mean_gap_pct=statistics.fmean(gaps) if gaps and valid == len(gaps) else None)
    return dict(valid=result["valid"], count=result["count"], mean_gap_pct=result["mean_gap_pct"],
                by_city_count=metrics)


def run_benchmark(folder, thinking="high"):
    from cef.config import load_json
    from cef.integrated_data import save_json
    from cef.round_benchmark import evaluate_snapshot

    plan, sources = benchmark_plan(folder)
    config, test = shared_config(folder, thinking)
    for child in ("dyn", "fix"):
        branch = folder / child
        if load_json(branch / "test_config.json") != test:
            raise ValueError(f"Branch external test differs from shared test: {branch}")
        verify_profile(load_json(branch / "search_config.json"), test, branch, thinking)
    external = folder / "external"
    save_json(external / "plan.json", plan)
    results = {}
    for index, (source_hash, source) in enumerate(sources.items(), 1):
        if paused(folder):
            return 130
        destination = external / "by_source" / source_hash
        print(f"TSPLIB60 solver {index}/{len(sources)} | {source_hash}", flush=True)
        result = evaluate_snapshot(source, config, test, destination,
                                   stop_requested=lambda: paused(folder), retry_interrupted=True)
        if result is None:
            return 130
        results[source_hash] = dict(benchmark_metrics(result, test),
                                    result_path=str(destination / "summary.json"))
    save_json(external / "summary.json", dict(benchmark="TSPLIB60", unique_sources=len(results),
                                             rounds=plan, by_source=results))
    invalid = [source_hash for source_hash, metrics in results.items() if not metrics["valid"]]
    print(f"External summary: {external / 'summary.json'} | invalid solvers={len(invalid)}", flush=True)
    return 1 if invalid else 0


def supervise(folder, steps, thinking="high"):
    from cef.cli import claim_owner
    from cef.integrated_data import save_json

    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=False)
    lease = claim_owner(folder)
    previous_handler = signal.getsignal(signal.SIGINT)
    current_search = None

    def request_pause(_signal, _frame):
        (folder / PAUSE).touch()
        if current_search is not None and current_search.is_dir():
            (current_search / "pause.request").touch()

    try:
        save_json(folder / MARKER, frozen_profile(thinking))
        control = folder / "worker_control"
        control.mkdir(exist_ok=True)
        claim_owner(control).unlink()
        (folder / PAUSE).unlink(missing_ok=True)
        signal.signal(signal.SIGINT, request_pause)
        options = (dict(creationflags=subprocess.CREATE_NEW_PROCESS_GROUP) if sys.platform == "win32"
                   else dict(start_new_session=True))
        with (folder / "overnight.log").open("a", encoding="utf-8", buffering=1) as log:
            def emit(line):
                print(line, end="", flush=True)
                log.write(line)
                log.flush()

            emit(f"Run: {folder}\n")
            for step in steps:
                if paused(folder):
                    break
                child, title = STAGES[step]
                current_search = folder / child / "search" if step < 4 else None
                if current_search is not None:
                    (current_search / "pause.request").unlink(missing_ok=True)
                if paused(folder):
                    break
                emit(f"Step {step} | {title}\n")
                with subprocess.Popen(worker_command(folder, step), cwd=ROOT, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                      errors="replace", **options) as process:
                    for line in process.stdout:
                        emit(line)
                    status = process.wait()
                if status and not paused(folder):
                    emit(f"Step {step} stopped | exit={status} | run={folder}\n")
                    return status
            if paused(folder):
                emit(f"Paused at a safe boundary. Resume with --run-dir \"{folder}\"\n")
                return 130
        return 0
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        lease.unlink()


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.step in (2, 3, 4) and args.run_dir is None:
        cli.error("Steps 2-4 require --run-dir")
    if args._worker and (args.step is None or args.dry_run or args.run_dir is None):
        cli.error("Invalid worker invocation")
    try:
        folder = run_path(args.run_dir)
        thinking = selected_thinking(folder, args.algorithm_thinking)
        steps = (args.step,) if args.step is not None else tuple(STAGES)
        if args.dry_run:
            return dry_run(folder, steps, thinking)
        if args._worker:
            from cef.cli import claim_owner

            if not (folder / "owner.lock").is_file():
                raise ValueError("Internal stage requires the overnight supervisor.")
            if paused(folder):
                return 130
            lease = claim_owner(folder / "worker_control")
            try:
                return run_benchmark(folder, thinking) if args.step == 4 else train_step(folder, args.step, thinking)
            finally:
                lease.unlink()
        if args.step in (2, 3, 4) and not folder.exists():
            raise ValueError("Run Step 1 before continuing this run.")
        return supervise(folder, steps, thinking)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Overnight stopped | {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
