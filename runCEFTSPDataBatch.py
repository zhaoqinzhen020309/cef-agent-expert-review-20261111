"""Continue the shared TSP Data Agent trial for training only."""
import argparse
import copy
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from cef.cli import claim_owner
from cef.config import load_json, validate
from cef.data import receipt
from cef.parent_selection import FINALIZATION_MODES
from cef.patch import digest
from cef.store import Archive, canonical
from cef_log_output import RunLog
from runCEFTSPDataTrial import FIXED_DATA_POLICY
from scripts.cef_alternating_launcher import run_folder, write_json


def prepare_branch(shared, arm):
    shared = shared.resolve()
    search = shared / "search"
    common = validate(load_json(shared / "search_config.json"))
    test = load_json(shared / "test_config.json")
    if (common.get("tsp_data_trial", {}).get("arm") != "shared"
            or not common.get("manual_rounds") or common.get("evaluate_each_round")
            or not (search / "facts.jsonl").is_file()):
        raise ValueError("Pass the original shared trial folder with training-only manual rounds")

    lease = claim_owner(search)
    try:
        parent = Archive(search)
        rounds = parent.of("round_complete")
        pending = parent.of("manual_step_requested")
        if ([item["round"] for item in rounds] != [1] or parent.of("manual_finished")
                or (pending and pending[-1]["target_round"] != 1)
                or parent.of("manifest") != [common]
                or [item["round"] for item in parent.of("round_feedback")] != [1]):
            raise ValueError("The shared trial must be at the completed round-one boundary")
        measured = {record["candidate_id"] for record in parent.of("measurement")
                    if record["valid"] and record["config_hash"] == rounds[0]["evaluation_hash"]}
        sources = {record["source_hash"] for record in parent.of("candidate")
                   if record["candidate_id"] in measured}
        if len(sources) < 2 or rounds[0]["winner"]["source_hash"] not in sources:
            raise ValueError("Round one did not deliver a winner and a distinct measured solver")

        folder = shared / ("dyn" if arm == "dynamic" else "fix")
        config = copy.deepcopy(common)
        config["run_dir"] = str(folder / "search")
        config["alternating_data_config"]["output_dir"] = str(folder / "rounds")
        config["tsp_data_trial"] = dict(arm=arm, workflow="training_only_v1",
                                        common_round=dict(journal=receipt(parent.path),
                                                          winner=rounds[0]["winner"]["source_hash"]))
        if arm == "fixed":
            config["data_policy_source"] = dict(source=FIXED_DATA_POLICY,
                                                source_hash=digest(FIXED_DATA_POLICY))
        config["implementation_source_manifest"].append(receipt(Path(__file__)))
        config = validate(config)

        if folder.exists():
            if (load_json(folder / "search_config.json") != config
                    or load_json(folder / "test_config.json") != test
                    or not (folder / "search" / "facts.jsonl").is_file()):
                raise ValueError(f"Existing continuation has different starting conditions: {folder}")
            return folder, config, test

        observations = shared / "measurements" / "facts.jsonl"
        with TemporaryDirectory(prefix="fork_", dir=shared) as temporary:
            stage = Path(temporary) / "run"
            branch_search = stage / "search"
            branch_search.mkdir(parents=True)
            shutil.copytree(search / "sources", branch_search / "sources")
            (stage / "measurements").mkdir()
            shutil.copyfile(observations, stage / "measurements" / "facts.jsonl")
            with (branch_search / "facts.jsonl").open("w", encoding="utf-8", newline="\n") as out:
                for event in parent.records:
                    row = dict(event, data=config) if event["kind"] == "manifest" else event
                    out.write(canonical(row) + "\n")
            write_json(stage / "search_config.json", config)
            write_json(stage / "test_config.json", test)
            stage.rename(folder)
        return folder, config, test
    finally:
        lease.unlink()


def schedule(folder, target):
    search = folder / "search"
    lease = claim_owner(search)
    try:
        archive = Archive(search)
        if archive.of("manual_finished"):
            raise ValueError("Training has already been finalized")
        count = len(archive.of("round_complete"))
        requested = archive.of("manual_step_requested")
        if target < count:
            raise ValueError("The target precedes already completed rounds")
        if count == target:
            return count
        previous = requested[-1]["target_round"] if requested else count
        if previous > count and previous != target:
            raise ValueError(f"Training target {previous} is still pending; resume with --until {previous}")
        if previous != target:
            archive.add("manual_step_requested", dict(target_round=target))
        return count
    finally:
        lease.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path, help="original shared trial Run directory")
    parser.add_argument("--arm", choices=("dynamic", "fixed"), default="dynamic")
    parser.add_argument("--until", type=int, default=4, help="absolute target round")
    parser.add_argument("--check", action="store_true", help="prepare and verify the branch without scheduling training")
    parser.add_argument("--selection-mode", choices=FINALIZATION_MODES,
                        help="assert the shared first round's frozen selection mode")
    args = parser.parse_args(argv)
    if args.selection_mode is not None:
        config_path = args.shared / "search_config.json"
        if not config_path.is_file():
            parser.error("--selection-mode requires an existing run with a frozen configuration")
        frozen = load_json(config_path).get("finalization_selection", {}).get("mode")
        if frozen != args.selection_mode:
            parser.error("--selection-mode differs from the frozen shared mode; start a new trial to change it")
    if args.until < 2:
        parser.error("--until must be at least 2")
    folder, config, test = prepare_branch(args.shared, args.arm)
    print(f"Training branch: {folder}", flush=True)
    if args.check:
        from cef.alternating import AlternatingEngine
        engine = AlternatingEngine(config, None)
        count = len(engine.archive.of("round_complete"))
        winner = engine.archive.of("round_complete")[0]["winner"]
        assert digest(engine.archive.read_source(winner["source_hash"])) == winner["source_hash"]
        print(f"Training continuation OK | arm={args.arm} | completed={count} | target={args.until}")
        if config.get("finalization_selection"):
            spec = config["finalization_selection"]
            print(f'Round selection | mode={spec["mode"]} | fixed64_tolerance_pp={spec["fixed64_tolerance_pp"]}')
        return 0
    if schedule(folder, args.until) < args.until:
        with RunLog(folder):
            result = run_folder(config, test, folder, resume=True)
        if result["rounds"] < args.until:
            print(f"Training stopped at {result['rounds']}/{args.until}. Repeat this command to continue.",
                  flush=True)
            return 0
    print(f"Training completed | arm={args.arm} | rounds={args.until} | TSPLIB60 deferred", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

