"""Choose the continuing TSP solver from complete training measurements."""
import math
import statistics

from .feedback import choose


FINALIZATION_MODES = ("scale_balanced", "equal_instance", "legacy_tolerance")
DEFAULT_FIXED64_TOLERANCE_PP = 0.015
LEGACY_TOLERANCE_PP = 0.015
SCORE_EPSILON = 1e-9


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _measurement_scores(measurement, panel, execution_by_id, mode, fixed_count, anchor_guard):
    ids = measurement.get("execution_ids", [])
    if not measurement.get("valid") or len(ids) != len(panel):
        return None
    by_instance = {}
    for eid in ids:
        execution = execution_by_id.get(eid)
        if (not execution or execution["candidate_id"] != measurement["candidate_id"]
                or not execution.get("valid") or not _finite(execution.get("fitness"))):
            return None
        by_instance[execution["instance_id"]] = execution
    if by_instance.keys() != panel.keys():
        return None

    buckets = {"<=150": [], "151-600": [], ">600": []}
    fixed = []
    anchors = {label: [] for label in buckets}
    reference_gaps = []
    thousand = []
    for index, (instance_id, row) in enumerate(panel.items()):
        execution = by_instance[instance_id]
        score = execution["fitness"]
        try:
            size = int(execution.get("group", row.get("n_cities")))
        except (TypeError, ValueError):
            return None
        if size < 1 or row.get("n_cities", size) != size:
            return None
        bucket = "<=150" if size <= 150 else "151-600" if size <= 600 else ">600"
        buckets[bucket].append(score)
        if row.get("panel_role") == "anchor32":
            anchors[bucket].append(score)
        if index < fixed_count:
            fixed.append(score)
            if mode == "legacy_tolerance":
                objective, reference = execution.get("objective"), row.get("reference")
                if not (_finite(objective) and objective > 0 and _finite(reference) and reference > 0):
                    return None
                reference_gaps.append(100 * (objective / reference - 1))
        elif size == 1000:
            thousand.append(score)

    size_buckets = {label: dict(count=len(scores), mean_relative_pct=statistics.fmean(scores))
                    for label, scores in buckets.items() if scores}
    scores = dict(measurement_id=measurement["measurement_id"],
                  equal_instance_pct=statistics.fmean(execution["fitness"] for execution in by_instance.values()),
                  fixed64_relative_pct=statistics.fmean(fixed),
                  scale_balanced_pct=statistics.fmean(b["mean_relative_pct"] for b in size_buckets.values()),
                  size_buckets=size_buckets)
    if anchor_guard:
        if not all(anchors.values()):
            return None
        scores["anchor32_balanced_pct"] = statistics.fmean(statistics.fmean(v) for v in anchors.values())
        scores["anchor32_size_buckets"] = {key: statistics.fmean(v) for key,v in anchors.items()}
    if mode == "legacy_tolerance":
        if not thousand:
            return None
        scores.update(original64_gap_pct=statistics.fmean(reference_gaps),
                      thousand_relative_pct=statistics.fmean(thousand))
    return scores


def choose_round_winner(rows, measurements, executions, *, evaluation_hash, incumbent_id, spec,
                        panel_size=128, fixed_count=64):
    """Rank only complete training receipts bound to the current epoch."""
    panel = {row["id"]: row for row in rows}
    if (not 0 < fixed_count <= panel_size or len(rows) != panel_size or len(panel) != panel_size
            or any(row.get("split", "train") != "train" for row in rows)):
        raise ValueError(f"round finalization requires {panel_size} distinct training cases and a nonempty fixed subset")

    mode = spec["mode"]
    tolerance = spec["fixed64_tolerance_pp"]
    execution_by_id = {row["execution_id"]: row for row in executions if row["config_hash"] == evaluation_hash}
    latest = {row["candidate_id"]: row for row in measurements if row["config_hash"] == evaluation_hash}
    scores = {}
    for cid, measurement in latest.items():
        result = _measurement_scores(measurement, panel, execution_by_id, mode, fixed_count, "anchor32_tolerance_pp" in spec)
        if result is not None:
            scores[cid] = result

    metric = {"scale_balanced": "scale_balanced_pct", "equal_instance": "equal_instance_pct",
              "legacy_tolerance": "thousand_relative_pct"}[mode]
    decision = dict(mode=mode, metric=metric, incumbent_id=incumbent_id, winner_id=None, scores=scores)
    if incumbent_id not in scores:
        return decision
    if mode == "legacy_tolerance":
        ordered = [incumbent_id] + [cid for cid in scores if cid != incumbent_id]
        legacy = {cid: (scores[cid]["original64_gap_pct"], scores[cid][metric]) for cid in ordered}
        decision.update(winner_id=select(legacy, dict(rule="thousand_city", original_tolerance_pp=LEGACY_TOLERANCE_PP)),
                        original_tolerance_pp=LEGACY_TOLERANCE_PP)
        return decision

    incumbent = scores[incumbent_id]
    if mode == "scale_balanced":
        fixed64_limit = incumbent["fixed64_relative_pct"] + tolerance
        decision.update(fixed64_tolerance_pp=tolerance, fixed64_limit_pct=fixed64_limit)
        for score in scores.values():
            score["fixed64_guard_passed"] = score["fixed64_relative_pct"] <= fixed64_limit
        if "anchor32_tolerance_pp" in spec:
            anchor_tolerance = spec["anchor32_tolerance_pp"]
            anchor_limit = incumbent["anchor32_balanced_pct"] + anchor_tolerance
            decision.update(anchor32_tolerance_pp=anchor_tolerance, anchor32_limit_pct=anchor_limit)
            for score in scores.values():
                score["anchor32_guard_passed"] = score["anchor32_balanced_pct"] <= anchor_limit
    improving = [cid for cid, score in scores.items()
                 if score.get("fixed64_guard_passed", True) and score.get("anchor32_guard_passed", True)
                 and score[metric] < incumbent[metric] - SCORE_EPSILON]
    decision["winner_id"] = min(improving, key=lambda cid: scores[cid][metric], default=incumbent_id)
    return decision


def select(scores, spec):
    """Scores are (original 64 reference gap, relative length on 1000-city cases)."""
    original = {cid: small for cid, (small, _) in scores.items()}
    original_winner = choose(original)
    if original_winner is None or spec["rule"] == "original64":
        return original_winner
    limit = original[original_winner] + spec["original_tolerance_pp"]
    return choose({cid: large for cid, (small, large) in scores.items() if small <= limit})


def select_measured(engine):
    spec = engine.config["parent_selection_trial"]
    candidates = engine.candidates()
    eligible = {cid for cid, candidate in candidates.items() if candidate["eligibility"]}
    if not eligible:
        return None
    original_count = engine.config.get("original_count", 64)
    references = {row["id"]: row["reference"] for row in engine.rows[:original_count]}
    large_ids = {row["id"] for row in engine.rows[original_count:] if row.get("n_cities") == 1000}
    executions = {row["execution_id"]: row for row in engine.archive.of("execution")
                  if row["config_hash"] == engine.eval_hash}
    by_candidate = {}
    for record in engine.archive.of("measurement"):
        cid = record["candidate_id"]
        if cid not in eligible or record["config_hash"] != engine.eval_hash:
            continue
        rows = {executions[eid]["instance_id"]: executions[eid] for eid in record["execution_ids"]}
        if not references.keys() <= rows.keys() or not large_ids or not large_ids <= rows.keys():
            raise ValueError("continuing solver requires complete original64 and thousand-city measurements")
        small = statistics.fmean(100 * (rows[key]["objective"] / ref - 1) for key, ref in references.items())
        large = statistics.fmean(rows[key]["fitness"] for key in sorted(large_ids))
        by_candidate.setdefault(cid, []).append((small, large))
    scores = {cid: tuple(statistics.fmean(values) for values in zip(*by_candidate[cid]))
              for cid in candidates if cid in eligible}
    winner = select(scores, spec)
    small, large = scores[winner]
    return dict(candidates[winner], original64_gap_pct=small, thousand_relative_pct=large,
                parent_selection_rule=spec["rule"])
