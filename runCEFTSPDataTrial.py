"""Compare adaptive Data Agent training with a fixed supplement from a shared first round."""
import argparse
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path, PureWindowsPath
import shutil
import statistics
from tempfile import TemporaryDirectory

from cef.billing import summarize_usage
from cef.cli import claim_owner
from cef.config import load_json, validate
from cef.data import receipt
from cef.instance_design import design_seeds
from cef.integrated_data import rules_from_manifest, save_json
from cef.patch import digest
from cef.recipes import dispatch
from cef.research_policy import DEFAULT_SOURCE, ProgramStore
from cef.store import Archive, canonical
from cef_log_output import RunLog
from runCEFResearch import CONFIG, ROOT
from scripts.cef_alternating_launcher import (
    add_research_launch_options, build_auto_config, research_launch_overrides, run_folder, write_json,
)

SEED = 2025
ROUNDS = 3
OUTPUT = ROOT / "experiments/cef_data_trial"
PANEL = (ROOT / "experiments/cef_relative_baseline/low_power_s2025_20261116"
         / "rounds/001/data/supplement_manifest.json")
FIXED_DATA_POLICY = DEFAULT_SOURCE + """
def rank_data(report, history):
    return None

def select_sources(current_source, candidates, history):
    return []
"""


def load_initial_panel(path):
    """Resolve the archived panel's receipts in this checkout without editing it."""
    manifest = load_json(path)
    manifest['train'] = [{k: v for k, v in row.items() if k != 'training_baseline'}
                         for row in manifest['train']]
    bundle = manifest['rule_bundle']['path']
    if Path(bundle).is_file():
        return manifest
    saved = PureWindowsPath(bundle)
    suffix = PureWindowsPath(*path.parent.relative_to(ROOT).parts, 'selected_rules.json')
    if not saved.is_absolute() or PureWindowsPath(*saved.parts[-len(suffix.parts):]) != suffix:
        raise FileNotFoundError(bundle)
    old_root = PureWindowsPath(*saved.parts[:-len(suffix.parts)])

    def relocate(value):
        if isinstance(value, list):
            return [relocate(item) for item in value]
        if not isinstance(value, dict):
            return value
        updated = {key: relocate(item) for key, item in value.items()}
        if 'path' in updated and isinstance(updated['path'], str):
            source = PureWindowsPath(updated['path'])
            if source.is_relative_to(old_root):
                updated['path'] = str(ROOT.joinpath(*source.relative_to(old_root).parts))
        return updated

    return relocate(manifest)


def build_trial(folder, workers, *, input_root=None, **new_research_options):
    # Use the archived rule bundle that actually reproduces the initial panel.
    # The separately prepared opening-focus panel replaced six seeds by hand.
    manifest = load_initial_panel(PANEL)
    rows = manifest["train"]
    plan = dispatch(rules_from_manifest(manifest), design_seeds(SEED, len(rows)))
    if len(rows) != 64 or any(
        row["generator_seed"] != item["instance_seed"]
        or any(row[key] != item[key] for key in ("id", "rule_version", "n_cities"))
        for row, item in zip(rows, plan, strict=True)
    ):
        raise ValueError("The frozen initial supplement does not match the data Agent's seed plan")

    # Import the historical instance design, not a measurement from another solver.
    # The original manifest and all referenced geometry stay immutable.
    origin = receipt(PANEL)
    inputs = folder.parent / "inputs" if input_root is None else Path(input_root)
    initial_supplement = inputs / origin["sha256"][:16] / "supplement_manifest.json"
    input_panel = {key: manifest[key] for key in ("protocol", "diagnostic", "rule_bundle")}
    input_panel["train"] = rows
    input_panel["derived_from"] = origin
    save_json(initial_supplement, input_panel)

    settings = dict(CONFIG, rounds=None, workers=workers, seeds=[SEED], data_seed=SEED,
                    initial_solver=ROOT / "cef/seeds/tsp.py", initial_supplement=initial_supplement,
                    historical_comparison_sources=[], branch_provenance=None,
                    baseline_benchmark=None, common_start_probe=False,
                    terminal_selection=False, round_benchmark=True, evaluate_each_round=False)
    settings.update(new_research_options)
    config, test = build_auto_config(settings, folder, SEED)
    config["tsp_data_trial"] = {"arm": "shared", "rounds": ROUNDS}
    config["implementation_source_manifest"].append(receipt(Path(__file__)))
    for kind, key in (("algorithm", "research_policy"), ("data", "data_policy")):
        # Resolve the active source once so registry changes cannot affect one arm.
        store = ProgramStore(config.pop(key + "_registry"), kind=kind)
        program = store.load()
        config[key + "_source"] = dict(source=program.source, source_hash=program.source_hash)
    return validate(config), test


def fork_arms(shared):
    """Keep immutable round-one evidence bound to its original files."""
    shared = shared.resolve()
    config = validate(load_json(shared / "search_config.json"))
    test = load_json(shared / "test_config.json")
    if config.get("tsp_data_trial") != {"arm": "shared", "rounds": ROUNDS}:
        raise ValueError("Pass the new trial's shared Run directory")
    search = shared / "search"
    if not (search / "facts.jsonl").is_file():
        raise ValueError("The shared run has no search journal")
    lease = claim_owner(search)
    try:
        archive = Archive(search)
        rounds = archive.of("round_complete")
        if len(rounds) != 1 or rounds[0]["round"] != 1 or archive.of("manual_finished"):
            raise ValueError("Complete the shared first round before starting the comparison")
        if archive.of("manifest") != [config]:
            raise ValueError("Shared search journal configuration changed")
        common = rounds[0]
        if not any(item["round"] == 1 for item in archive.of("round_feedback")):
            raise ValueError("The shared first round has no saved research feedback")
        legal = {m["candidate_id"] for m in archive.of("measurement")
                 if m["valid"] and m["config_hash"] == common["evaluation_hash"]}
        sources = {c["source_hash"] for c in archive.of("candidate") if c["candidate_id"] in legal}
        if len(sources) < 2:
            raise ValueError("The shared first round needs two distinct, legally measured solver versions")
        observations = shared / "measurements" / "facts.jsonl"
        common_observations = len(Archive(observations.parent).of("observation")) if observations.is_file() else 0
        ancestry = dict(run=str(shared), journal=receipt(archive.path), winner=common["winner"]["source_hash"],
                        search_events=len(archive.records), solver_observations=common_observations)
        arms = []
        for label in ("dynamic", "fixed"):
            folder = shared / label
            arm = copy.deepcopy(config)
            arm.update(run_dir=str(folder / "search"), manual_rounds=False, max_iterations=ROUNDS,
                       tsp_data_trial=dict(arm=label, rounds=ROUNDS, common_round=ancestry))
            arm["alternating_data_config"]["output_dir"] = str(folder / "rounds")
            if label == "fixed":
                # The integrated provider already has an explicit keep-current
                # path when the bound data policy selects no comparison pair.
                arm["data_policy_source"] = dict(source=FIXED_DATA_POLICY,
                                                 source_hash=digest(FIXED_DATA_POLICY))
            arm = validate(arm)
            if folder.exists():
                if (load_json(folder / "search_config.json") != arm
                        or load_json(folder / "test_config.json") != test
                        or not (folder / "search" / "facts.jsonl").is_file()):
                    raise ValueError(f"Existing {label} arm does not match this shared round")
            else:
                with TemporaryDirectory(prefix="fork_", dir=shared) as temporary:
                    staging = Path(temporary) / label
                    branch_search = staging / "search"
                    branch_search.mkdir(parents=True)
                    shutil.copytree(search / "sources", branch_search / "sources")
                    if observations.is_file():
                        (staging / "measurements").mkdir()
                        shutil.copyfile(observations, staging / "measurements" / "facts.jsonl")
                    with (branch_search / "facts.jsonl").open("w", encoding="utf-8", newline="\n") as out:
                        for event in archive.records:
                            row = dict(event, data=arm) if event["kind"] == "manifest" else event
                            out.write(canonical(row) + "\n")
                    write_json(staging / "search_config.json", arm)
                    write_json(staging / "test_config.json", test)
                    staging.rename(folder)
            arms.append(folder)
        return arms
    finally:
        lease.unlink()


def summarize(shared, completed):
    arms = {}
    for folder, result in completed:
        test = result["test"]
        rows = test["cases"]
        large = [row["gap_pct"] for row in rows if len(row["solution"]) >= 1000]
        if (not test["valid"] or test["count"] != 60 or len(rows) != 60 or len(large) != 15
                or result["best"]["source_hash"] != test["source_hash"]):
            raise ValueError(f"{folder.name} did not produce a valid frozen TSPLIB60 result")
        history = Archive(folder / "search", read_only=True)
        trial = history.of("manifest")[0].get("tsp_data_trial", {})
        common = trial.get("common_round", {})
        search_events = history.records[common.get("search_events", 0):]
        data_path = folder / "data_agent" / "facts.jsonl"
        data_events = Archive(data_path.parent, read_only=True).records if data_path.is_file() else []
        observations = folder / "measurements" / "facts.jsonl"
        observed = len(Archive(observations.parent, read_only=True).of("observation")) if observations.is_file() else 0
        def usage(events):
            return summarize_usage([row["data"] for row in events if row["kind"] == "charge"])
        arms[folder.name] = dict(
            source_hash=test["source_hash"], tsplib60_mean_gap_pct=test["mean_gap_pct"],
            thousand_city=dict(count=len(large), mean_gap_pct=statistics.fmean(large)),
            benchmark=str(folder / "round_benchmarks" / f"{ROUNDS:03d}" / "summary.json"),
            usage=dict(algorithm=usage(search_events), data=usage(data_events),
                       new_solver_observations=observed - common.get("solver_observations", 0)),
            data_selection=[dict(round=e["round"], selected=e["selection"]["selected"])
                            for e in history.of("data_round_complete") if e["round"] > 1],
        )
    dynamic, fixed = arms["dynamic"], arms["fixed"]
    report = dict(
        arms=arms,
        dynamic_minus_fixed_gap_pp=dynamic["tsplib60_mean_gap_pct"] - fixed["tsplib60_mean_gap_pct"],
        dynamic_minus_fixed_thousand_gap_pp=(dynamic["thousand_city"]["mean_gap_pct"]
                                              - fixed["thousand_city"]["mean_gap_pct"]),
    )
    write_json(shared / "comparison_summary.json", report)
    return report


def run_trial_folder(folder, config, test, *, resume):
    with RunLog(folder):
        return run_folder(config, test, folder, resume)


def finish_comparison(shared):
    completed = []
    for folder in fork_arms(shared):
        output = folder / "trial_result.json"
        if output.is_file():
            result = load_json(output)
        else:
            result = run_trial_folder(folder, validate(load_json(folder / "search_config.json")),
                                      load_json(folder / "test_config.json"), resume=True)
            if result["status"] != "finished":
                print(f'Continue both arms: python .\\runCEFTSPDataTrial.py --continue "{shared}"', flush=True)
                return 0
            write_json(output, result)
        completed.append((folder, result))
    report = summarize(shared, completed)
    for label, row in report["arms"].items():
        print(f'{label} | TSPLIB60={row["tsplib60_mean_gap_pct"]:.6f}% | '
              f'1000+={row["thousand_city"]["mean_gap_pct"]:.6f}%')
    print("Comparison:", shared / "comparison_summary.json")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true")
    action.add_argument("--continue", dest="shared", type=Path,
                        help="start or continue both arms after the shared round")
    action.add_argument("--resume", type=Path, help="resume the shared round or one specific arm")
    action.add_argument("--pause", type=Path, help="pause the current Run at a safe boundary")
    parser.add_argument("--workers", type=int, default=8, help="parallel solvers for a new trial")
    add_research_launch_options(parser)
    args = parser.parse_args(argv)
    overrides = research_launch_overrides(args)
    if (args.resume or args.shared or args.pause) and overrides:
        parser.error("selection and request options cannot change an existing run")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.pause:
        from scripts.cef_alternating_launcher import main as alternating_main
        return alternating_main(CONFIG, ["--pause", str(args.pause)])
    if args.shared:
        return finish_comparison(args.shared.resolve())
    if args.resume:
        folder = args.resume.resolve()
        config = validate(load_json(folder / "search_config.json"))
        if not config.get("tsp_data_trial"):
            raise ValueError("This is not a shared Data Agent trial or one of its arms")
        test = load_json(folder / "test_config.json")
    else:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime("%m%d_%H%M%S_%f")
        folder = OUTPUT / f"s{SEED}_{stamp}"
        if args.check:
            with TemporaryDirectory(prefix="cef_data_trial_check_") as temporary:
                config, _ = build_trial(Path(temporary) / folder.name, args.workers, **overrides)
            print(f"Data Agent trial configuration OK | shared=1 | each arm={ROUNDS} rounds total | "
                  f"original=64 | supplement=64 | test=60 | seed={SEED} | workers={args.workers}")
            spec = config["finalization_selection"]
            print(f'Round selection | mode={spec["mode"]} | fixed64_tolerance_pp={spec["fixed64_tolerance_pp"]}')
            return 0
        config, test = build_trial(folder, args.workers, **overrides)
    result = run_trial_folder(folder, config, test, resume=args.resume is not None)
    if config["tsp_data_trial"]["arm"] == "shared" and result.get("rounds") == 1:
        print(f'Continue both arms: python .\\runCEFTSPDataTrial.py --continue "{folder}"', flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

