"""Freeze the calibration inputs from the archived runs into a Python-only payload."""

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import textwrap
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLOUD_ARCHIVE = ROOT.parent / "cef_cloud_results_20261128" / "experiments" / "cef_fce_trial"
RUNS = {
    2025: "s2025_20261127_173405_588226",
    2026: "s2026_20261127_200437_284000",
    2027: "s2027_20261127_231928_090471",
}
CLOUD_SOLVERS = {
    "26_R2_4d37641b": 2026,
    "26_R4_draft_2c4c93c2": 2026,
    "26_R4_synth_c454137b": 2026,
    "26_R1_9956d512": 2026,
    "27_R4_7c9b0174": 2027,
    "27_R2_88d81beb": 2027,
    "27_R3_2d590f38": 2027,
    "25_R4_2f3dd1fc": 2025,
}
AUXILIARY = {
    "25_R1_43a0071c": 2025,
    "25_R2_f0e43b49": 2025,
    "25_R3_afffd9ce": 2025,
    "27_R1_e3a03b7e": 2027,
}
LOCAL_SOLVERS = {
    "local_f7beab37": ("cef_fce_trial/fork_r3_20261127_101859_282320", "FCE R4 f7beab37"),
    "local_v20_9f6f076c": ("cef_fce_trial/s2025_20261125_204106_247747", "FCE v2.0 final"),
    "old_fix_F4": ("cef_v1_trial/s2025_20261124_224530_297183", "CEF v1.0 F4"),
}
FAMILIES = (
    "uniform", "clusters", "jittered_grid", "ring", "spiral", "curved_band",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def events(path):
    with path.open(encoding="utf-8-sig") as handle:
        for row in handle:
            yield json.loads(row)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def pack(blob):
    return base64.b85encode(zlib.compress(blob, level=9)).decode("ascii")


def source_record(path, sid, origin):
    body = path.read_bytes()
    if digest(body) != sid:
        raise ValueError(f"solver bytes do not match the archived hash: {path}")
    return dict(sha256=sid, source=body.decode("utf8"), origin=origin)


def truth_record(path, sid, origin, run, expected_benchmark):
    identity = read(path / "freeze.json")
    summary = read(path / "summary.json")
    if (identity["source_hash"] != sid or summary["source_hash"] != sid
            or identity["seconds"] != 60 or identity["repeats"] != 1
            or set(identity["seeds"].values()) != {2025}
            or (origin == "cloud" and identity["workers"] != 16)
            or not summary["valid"] or summary["count"] != 60
            or summary["evaluation_metric"] != "tsplib_original_distance_v1"):
        raise ValueError(f"TSPLIB60 archive protocol mismatch: {path}")
    benchmark = {r["id"]: (r["n"], r["reference"]) for r in identity["benchmark"]}
    if benchmark != expected_benchmark or set(identity["seeds"]) != {f"{case}:0" for case in benchmark}:
        raise ValueError(f"TSPLIB60 case contract mismatch: {path}")
    cases = {}
    for row in summary["cases"]:
        case = row["instance_id"]
        objective, reference = int(row["objective"]), int(row["reference"])
        if (case in cases or not row["valid"] or row["seed"] != 2025 or row["repeat"] != 0
                or reference != benchmark[case][1] or row["objective"] != objective
                or row["reference"] != reference or objective <= 0 or reference <= 0):
            raise ValueError(f"TSPLIB60 archived result is invalid: {path}/{case}")
        cases[case] = dict(n=benchmark[case][0], reference=reference, objective=objective)
    if (cases.keys() != benchmark.keys()
            or not math.isclose(summary["mean_gap_pct"],
                                fmean(100 * (v["objective"] / v["reference"] - 1) for v in cases.values()),
                                abs_tol=1e-10)):
        raise ValueError(f"TSPLIB60 archive summary does not match case results: {path}")
    return dict(cases=cases, origin=origin, workers=identity["workers"], run=run, sha256=sid)


def collect_run(path, seed):
    manifest = read(path / "fce_manifest.json")["profile"]
    if manifest["seed"] != seed or manifest["seconds"] != 60 or manifest["workers"] != 16:
        raise ValueError(f"unexpected cloud training protocol: {path}")
    rounds, cases = [], {}
    for event in events(path / "training" / "facts.jsonl"):
        row = event["data"]
        if event["kind"] == "round":
            rounds.append(row)
        elif event["kind"] == "synthetic_case":
            cases[row["id"]] = row
    if [r["round"] for r in rounds] != list(range(5)) or any(len(set(r["board"])) != 64 for r in rounds):
        raise ValueError(f"missing historical boards: {path}")

    lengths = defaultdict(dict)
    for event in events(path / "measurements" / "facts.jsonl"):
        if event["kind"] != "measurement":
            continue
        row = event["data"]
        result = row["record"]
        if row["seed"] != seed or row["seconds"] != 60 or result["seed"] != seed or row["case"] not in cases:
            raise ValueError(f"unexpected synthetic measurement identity: {path}")
        if result["valid"]:
            objective = result["objective"]
            if not math.isfinite(objective) or objective <= 0:
                raise ValueError(f"invalid synthetic objective: {path}")
            lengths[row["source"]][row["case"]] = objective
    return rounds, cases, lengths


def size_bucket(n):
    return sum(n >= bound for bound in (200, 500, 1000))


def family(label):
    # These are generator metadata names frozen in the run, never solver scores.
    if any(word in label for word in ("wavy_serp_band", "ring_perturbed", "serp_", "hairpin")):
        return "curved_band"
    if "spiral" in label or "pinwheel" in label:
        return "spiral"
    if any(word in label for word in ("ring", "annulus", "shell", "concentric")):
        return "ring"
    if "uniform" in label:
        return "uniform"
    if any(word in label for word in ("grid", "lattice")):
        return "jittered_grid"
    if any(word in label for word in ("cluster", "clump", "microcluster", "archipelago")):
        return "clusters"
    return "other"


def select_cases(rows):
    """Balance sizes and topologies using cache availability but never scores."""
    selected, integer, reused_geometries = [], [], set()
    integer_families = Counter()
    for bucket in range(4):
        pool = [r for r in rows if size_bucket(r["n"]) == bucket]
        picked = []
        families = Counter()
        origins = Counter()
        for i in range(12):
            available = [r for r in pool if r["geometry"] not in reused_geometries
                         and (r["family"] in FAMILIES or i >= len(FAMILIES))]
            if not available:
                raise ValueError(f"cannot fill D48 size bucket {bucket}")
            row = min(available, key=lambda r: (
                families[r["family"]], origins[r["seed"]], -r["cache_count"], r["id"],
            ))
            picked.append(row)
            reused_geometries.add(row["geometry"])
            families[row["family"]] += 1
            origins[row["seed"]] += 1
        selected.extend(picked)
        # Spread the integer panel across four families where available.
        picked_families = Counter()
        for _ in range(4):
            row = min((r for r in picked if r["id"] not in integer),
                      key=lambda r: (picked_families[r["family"]], integer_families[r["family"]],
                                     r["family"] == "other", -r["cache_count"], r["id"]))
            integer.append(row["id"])
            picked_families[row["family"]] += 1
            integer_families[row["family"]] += 1
    if not set(FAMILIES).issubset(r["family"] for r in selected):
        raise ValueError("D48 lacks a required generator family")
    return selected, integer


def coordinates(case, run):
    coordinates = np.load(run / "coordinates" / f'{case["id"]}.npy', allow_pickle=False)
    points = np.ascontiguousarray(coordinates, dtype="<f8")
    data = points.tobytes()
    if (points.shape != (case["n"], 2) or digest(data) != case["id"]
            or not np.isfinite(points).all() or points.min() < 0 or points.max() > 1
            or len(np.unique(points, axis=0)) != case["n"]):
        raise ValueError(f"archived geometry does not match its identity: {case['id']}")
    ordering = np.lexsort((points[:, 1], points[:, 0]))
    if digest(points[ordering].tobytes()) != case["geometry"]:
        raise ValueError(f"archived geometry fingerprint mismatch: {case['id']}")
    return pack(data)


def collect(archive):
    rulers = read(ROOT / "benchmarks" / "historical_tsplib60_rulers.json")["rulers"]
    benchmark = {r["id"]: (r["n"], r["reference"]) for r in
                 read(ROOT / "data" / "tsplib60_original_distance_manifest.json")["instances"]}
    sources, truth, historical, rows = {}, {}, {}, []
    ids_by_run, measured = {}, {}
    for seed, name in RUNS.items():
        run = archive / name
        rounds, cases, lengths = collect_run(run, seed)
        measured[seed] = lengths
        ranking = rounds[-1]["selection"]["ranking"]
        ids = {sid: next(label for label, origin in {**CLOUD_SOLVERS, **AUXILIARY}.items()
                         if origin == seed and sid.startswith(label.rsplit("_", 1)[-1])) for sid in ranking}
        seed_sid = rounds[0]["champion"]
        ids_by_run[seed] = {**ids, seed_sid: "Frozen_Seed"}
        for sid, label in ids.items():
            path = run / "external" / "by_source" / sid
            truth[label] = truth_record(path, sid, "cloud", name, benchmark)
            if label in CLOUD_SOLVERS:
                sources[label] = source_record(run / "training" / "sources" / f"{sid}.py", sid, "cloud")
                if source_record(path / "solver.py", sid, "cloud") != sources[label]:
                    raise ValueError(f"training and external solver differ: {label}")
        seed_record = source_record(run / "training" / "sources" / f"{seed_sid}.py", seed_sid, "seed")
        if sources.setdefault("Frozen_Seed", seed_record) != seed_record:
            raise ValueError("cloud archive runs used different frozen seeds")
        boards = [r["board"] for r in rounds]
        union = set().union(*map(set, boards))
        historical[str(seed)] = dict(
            run=name, sources=list(ids.values()), boards=boards,
            cities={case: cases[case]["n"] for case in union},
            lengths={label: {cid: value for cid, value in lengths[sid].items() if cid in union}
                     for sid, label in ids_by_run[seed].items()},
        )
        support = Counter(cid for sid, label in ids_by_run[seed].items()
                          if label in sources for cid in lengths[sid])
        rows.extend({**row, "generator_seed": row["seed"], "seed": seed, "run": name,
                     "family": family(row["hypothesis"]), "cache_count": support[row["id"]]}
                    for row in cases.values() if "relabel_of" not in row and support[row["id"]])

    for label, (name, marker) in LOCAL_SOLVERS.items():
        sid = rulers[marker]["source_sha256"]
        path = ROOT / "experiments" / name / "external" / "by_source" / sid
        sources[label] = source_record(path / "solver.py", sid, "local")
        truth[label] = truth_record(path, sid, "local", name.rsplit("/", 1)[-1], benchmark)

    selected, int_cases = select_cases(rows)
    cache = {label: {} for label in sources}
    cases = {}
    for row in selected:
        cid, seed = row["id"], row["seed"]
        cases[cid] = dict(
            n=row["n"], seed=seed, coordinates=coordinates(row, archive / row["run"]),
            label=row["hypothesis"], family=row["family"], run=row["run"], geometry=row["geometry"],
            generator=row["generator"], generator_seed=row["generator_seed"], parameters=row["parameters"],
        )
        for sid, label in ids_by_run[seed].items():
            if label in cache and cid in measured[seed][sid]:
                cache[label][cid] = measured[seed][sid][cid]
    return dict(sources=sources, cases=cases, int_cases=int_cases, cache=cache, truth=truth,
                historical=historical)


def render(data):
    payload = pack(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
    parts = "\n".join(f"    {line!r}" for line in textwrap.wrap(payload, width=100,
                                                                 break_on_hyphens=False))
    return ('"""Frozen calibration fixtures generated by scripts/build_eval_calib_fixtures.py."""\n\n'
            'import base64\nimport json\nimport zlib\n\n\n_PAYLOAD = (\n' + parts + '\n)\n\n\n'
            'def load_fixtures():\n'
            '    """Return a fresh copy of the frozen sources, geometries and receipts."""\n'
            '    return json.loads(zlib.decompress(base64.b85decode(_PAYLOAD)))\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=CLOUD_ARCHIVE)
    parser.add_argument("--output", type=Path, default=ROOT / "cef" / "eval_calib_fixtures.py")
    args = parser.parse_args()
    payload = collect(args.archive)
    result = render(payload)
    compile(result, args.output.name, "exec")
    args.output.write_text(result, encoding="utf8", newline="\n")
    print(f"{args.output}: {len(result.encode())} bytes, {len(payload['cases'])} cases, "
          f"{sum(map(len, payload['cache'].values()))} archived measurements.")


if __name__ == "__main__":
    main()
