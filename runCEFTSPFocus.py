"""One TSP opening-search trial starting from the archived first-round winner."""
import copy
import sys
from pathlib import Path

import numpy as np

from cef.config import file_hash, load_json
from cef.data import receipt
from cef.instance_design import generate_coordinates, write_json
from runCEFResearch import CONFIG as RESEARCH_CONFIG

ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT / "experiments/cef_relative_baseline/low_power_s2025_20261116"
PREPARATION = ROOT / "experiments/cef_tsp_opening_focus/prepared_20261121"
START = PREVIOUS / "rounds/001/best_solver.py"
START_HASH = "0fa154112c74294451521d272808f62a07881c858201cbdd20935d8cfcb9932c"
BASE_MANIFEST = PREVIOUS / "rounds/001/data/supplement_manifest.json"
PLAN = ((1000, 4), (100, 2))


def prepare():
    if file_hash(START) != START_HASH:
        raise ValueError("archived round-one winner has changed")
    source = receipt(BASE_MANIFEST)
    prior_rows = load_json(BASE_MANIFEST)["train"]
    rows = [{key: value for key, value in row.items() if key != "training_baseline"} for row in prior_rows]
    selected = [index for size, count in PLAN
                for index in [i for i, row in enumerate(rows) if row["n_cities"] == size][:count]]
    if len(rows) != 64 or len(selected) != 6:
        raise ValueError("archived panel does not cover the fixed probe plan")
    fresh_ids = [rows[index]["id"] for index in selected]
    PREPARATION.mkdir(parents=True, exist_ok=True)
    manifest_path = PREPARATION / "supplement_manifest.json"
    identity = dict(parent=receipt(START), source_panel=source, replacements=fresh_ids,
                    generator_seeds=[2026112100 + number for number in range(6)])
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        if manifest.get("focus_provenance") != identity:
            raise ValueError("prepared panel provenance changed")
        return manifest_path, fresh_ids
    for number, index in enumerate(selected):
        row = rows[index]
        generator = row["source"]["generator"]
        parameters = row["source"]["parameters"]
        for binding in (generator, parameters):
            if file_hash(binding["path"]) != binding["sha256"]:
                raise ValueError("archived generator or parameters changed")
        code = Path(generator["path"]).read_text(encoding="utf-8-sig")
        seed = identity["generator_seeds"][number]
        args = (code, load_json(parameters["path"]), row["n_cities"], seed, 10)
        points = generate_coordinates(*args)
        if points != generate_coordinates(*args):
            raise ValueError("fresh probe generation is not reproducible")
        coordinates = np.asarray(points, dtype=float)
        matrix = np.linalg.norm(coordinates[:, None] - coordinates[None, :], axis=2)
        path = PREPARATION / (row["id"] + ".npz")
        np.savez(path, coordinates=coordinates, distance_matrix=matrix)
        row.update(receipt(path), generator_seed=seed)
    manifest = dict(protocol="relative_baseline_dynamic_v1", diagnostic=False, train=rows,
                    focus_provenance=identity)
    write_json(manifest_path, manifest)
    return manifest_path, fresh_ids


def main(argv=None):
    from cef_log_output import launch

    argv = sys.argv[1:] if argv is None else argv
    manifest, fresh_ids = prepare()
    settings = copy.deepcopy(RESEARCH_CONFIG)
    settings.update(initial_solver=START, initial_supplement=manifest, branch_provenance=None,
                    historical_comparison_sources=[], terminal_selection=False,
                    fixed_training_panel=True, output_dir=PREPARATION.parent/'verified',
                    algorithm_focus=dict(
                        host_measurement="tsp_first_descent",
                        question="Can the first local descent produce a shorter tour on thousand-city training instances while preserving the 60-second outcome?",
                        thousand_city_cases=fresh_ids[:4], small_controls=fresh_ids[4:],
                        experiment="Call measure_research_focus after saving a candidate. Supply only candidate_source_id. "
                                   "The host supplies the identical starting tours and records first-descent and 60-second lengths. "
                                   "Use the small control cases for regression checks. The external benchmark is unavailable to search.",
                        delivery="Submit one complete PAB candidate. Report the focused evidence for the exact final source. "
                                 "A tie or regression is a measured result. If you change research direction, record the reason in update_research; "
                                 "the original question remains open without the matching evidence."))
    print("TSP opening focus | one algorithm round | host-run common-start measurement", flush=True)
    return launch(settings, argv)


if __name__ == "__main__":
    raise SystemExit(main())
