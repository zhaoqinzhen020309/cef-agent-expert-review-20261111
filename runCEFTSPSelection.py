"""Run one arm of the weak-start TSP parent-selection comparison."""
import argparse
from copy import deepcopy

from cef.config import file_hash
from runCEFTSPBatch import PANEL, PANEL_HASH
from runCEFResearch import CONFIG, ROOT


def settings(rule, rounds, workers):
    if file_hash(PANEL) != PANEL_HASH:
        raise ValueError("Fixed comparison supplement changed")
    config = deepcopy(CONFIG)
    config.update(
        initial_solver=ROOT / "cef/seeds/tsp.py",
        initial_supplement=PANEL,
        branch_provenance=None,
        historical_comparison_sources=[],
        common_start_probe=False,
        fixed_training_panel=True,
        terminal_selection=False,
        algorithm_focus=None,
        baseline_benchmark=None,
        round_benchmark=True,
        evaluate_each_round=False,
        rounds=rounds,
        workers=workers,
        parent_selection_trial=dict(rule=rule, original_tolerance_pp=0.015),
        output_dir=ROOT / "experiments/cef_tsp_parent_selection" / rule,
    )
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--rule", choices=("original64", "thousand_city"), default="original64")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=8)
    args, other = parser.parse_known_args(argv)
    if "--help" in other or "-h" in other:
        print("Comparison options: --rule {original64,thousand_city} --rounds N --workers N", flush=True)
    if args.rounds < 2 or args.workers < 1:
        parser.error("at least two rounds and one worker required")
    from cef_log_output import launch
    return launch(settings(args.rule, args.rounds, args.workers), other)


if __name__ == "__main__":
    raise SystemExit(main())
