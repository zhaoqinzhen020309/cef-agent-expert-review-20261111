"""Manual CEF TSP trial from the verified batched-exchange solver."""
from copy import deepcopy
from pathlib import Path

from cef.config import file_hash, load_json
from runCEFResearch import CONFIG as RESEARCH_CONFIG

ROOT = Path(__file__).resolve().parent
START = ROOT / "cef/seeds/tsp_batch_twelve.py"
START_HASH = "8183fe32e2518cb5334dbc53e1d9158a79e426cf69e7f5b0d7f9c81bb6285d43"
PANEL = ROOT / "experiments/cef_tsp_opening_focus/prepared_20261121/supplement_manifest.json"
PANEL_HASH = "ece963afdc007e7199df138b178a6ab41bf481f527c5259a579772aba1e049c8"


def settings():
    if file_hash(START) != START_HASH:
        raise ValueError("TSP batch-search starting solver changed")
    if file_hash(PANEL) != PANEL_HASH:
        raise ValueError("TSP batch-search training panel changed")
    rows = load_json(PANEL)["train"]
    large = [row["id"] for row in rows if row["n_cities"] == 1000]
    small = [row["id"] for row in rows if row["n_cities"] == 100]
    config = deepcopy(RESEARCH_CONFIG)
    config.update(
        initial_solver=START,
        initial_supplement=PANEL,
        branch_provenance=None,
        historical_comparison_sources=[],
        terminal_selection=False,
        fixed_training_panel=True,
        output_dir=ROOT / "experiments/cef_tsp_batch",
        algorithm_focus=dict(
            question="Can we improve the final 60-second large-instance tour by modifying the later batch-search phase?",
            large_training_cases=large,
            small_control_cases=small,
            experiment=(
                "Use compare_sources with progress=true to compare the incumbent and a concrete candidate "
                "on the same training cases and solver seed. Study the later part of the search and "
                "judge the intervention by the final on-time 60-second tour. "
                "Use the small cases to check regressions."
            ),
            delivery="Submit one complete solver candidate through the existing PAB submission tool.",
        ),
    )
    return config


def main(argv=None):
    from cef_log_output import launch
    print("TSP batch search | one manual round | new measured starting solver", flush=True)
    return launch(settings(), argv)


if __name__ == "__main__":
    raise SystemExit(main())
