import math
from types import SimpleNamespace

import pytest

from cef.parent_selection import choose_round_winner
from cef.paired_data import comparison_sources, paired_summary


def test_r2_cannot_select_seed_as_witness():
    class Archive:
        def of(self, kind):
            return [{"candidate_id": cid, "valid": True}
                    for cid in ("warm_start", "r1")] if kind == "measurement" else []
    engine = SimpleNamespace(config={"tsp_v12": True}, archive=Archive(), candidates=lambda: {
        "warm_start": {"candidate_id": "warm_start", "source_hash": "seed"},
        "r1": {"candidate_id": "r1", "source_hash": "r1"},
    })
    assert comparison_sources(engine, engine.candidates()["r1"]) == ["r1", "r1"]


def test_horizon_score_balances_sizes_and_requires_long_to_win():
    rows = [{"id": str(i), "n_cities": n, "objectives": {"long": x, "short": 1.0}}
            for i, (n, x) in enumerate([(100, 0.9), (100, 0.9), (500, 0.8), (1000, 0.7)])]
    report = paired_summary(rows, ["long", "short"], balanced=True, horizon=True)
    assert report["admissible"]
    assert report["scale_balanced_abs_log_ratio"] == pytest.approx(
        sum(-math.log(x) for x in (.9, .8, .7)) / 3)
    for row in rows:
        row["objectives"]["long"] = 1.1
    assert not paired_summary(rows, ["long", "short"], balanced=True, horizon=True)["admissible"]


def test_anchor_guard_blocks_candidate_with_better_overall_score():
    rows = [{"id": str(i), "n_cities": n, "panel_role": role} for i, (n, role) in enumerate(
        [(100, "original"), (100, "anchor32"), (500, "anchor32"), (1000, "anchor32"),
         (100, "dynamic32"), (500, "dynamic32"), (1000, "dynamic32")])]
    executions, measurements = [], []
    for cid, values in (("parent", [0] * 7), ("challenger", [0, 0, .04, .04, -1, -1, -1])):
        ids = []
        for row, value in zip(rows, values):
            eid = cid + row["id"]
            executions.append(dict(execution_id=eid, candidate_id=cid, config_hash="e",
                                   instance_id=row["id"], valid=True, fitness=value))
            ids.append(eid)
        measurements.append(dict(candidate_id=cid, config_hash="e", valid=True,
                                 measurement_id=cid, execution_ids=ids))
    decision = choose_round_winner(rows, measurements, executions, evaluation_hash="e",
        incumbent_id="parent", spec=dict(mode="scale_balanced", fixed64_tolerance_pp=.015,
        anchor32_tolerance_pp=.015), panel_size=7, fixed_count=1)
    assert decision["winner_id"] == "parent"
    assert decision["scores"]["challenger"]["anchor32_guard_passed"] is False


def test_code_metrics_find_dead_helpers_and_constant_unreachable_branch():
    from cef.solver_quality import solver_quality
    original = "def solve():\n    return 1\n"
    source = ("def unused():\n    return 3\n\n# ignored\n"
              "def solve():\n    if False:\n        return 2\n    return 1\n")
    report = solver_quality(source, original)
    assert report["loc_delta"] == 4
    assert report["dead_functions"] == ["unused"]
    assert report["unreachable_lines"] == [6]
