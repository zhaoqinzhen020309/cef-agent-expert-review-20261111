from pathlib import Path
from types import SimpleNamespace

import pytest

from cef import parent_selection
from cef.alternating import AlternatingEngine
from cef.config import load_json
from cef.store import Archive


def _panel(supplement=None):
    if supplement is None:
        supplement = [100] * 32 + [500] * 16 + [1000] * 16
    return [dict(id=f"case_{index}", n_cities=size, reference=100, split="train")
            for index, size in enumerate([100] * 64 + supplement)]


def _record(rows, candidate, scores, *, epoch="current", invalid=None):
    execution_ids = [f"{epoch}:{candidate}:{row['id']}" for row in rows]
    executions = [dict(execution_id=execution_id, instance_id=row["id"],
                       candidate_id=candidate, config_hash=epoch, valid=index != invalid,
                       objective=100 + score, fitness=score, group=str(row["n_cities"]))
                  for index, (execution_id, row, score) in enumerate(zip(execution_ids, rows, scores, strict=True))]
    return dict(candidate_id=candidate, measurement_id=f"{epoch}:{candidate}",
                config_hash=epoch, valid=True, fitness=sum(scores) / len(scores),
                execution_ids=execution_ids), executions


def _rank(rows, *bundles, mode="scale_balanced", tolerance=0.015):
    return parent_selection.choose_round_winner(
        rows, [measurement for measurement, _ in bundles],
        [execution for _, executions in bundles for execution in executions],
        evaluation_hash="current", incumbent_id="incumbent",
        spec=dict(mode=mode, fixed64_tolerance_pp=tolerance),
    )


def test_scale_balanced_can_promote_a_large_case_tradeoff_that_equal_instance_keeps():
    rows = _panel()
    incumbent = _record(rows, "incumbent", [0] * 128)
    scores = [0.01] * 64 + [0.8] * 32 + [0.2] * 16 + [-1.1] * 16
    child = _record(rows, "child", scores)

    balanced = _rank(rows, incumbent, child)
    equal = _rank(rows, incumbent, child, mode="equal_instance")
    assert balanced["winner_id"] == "child"
    assert balanced["scores"]["child"]["scale_balanced_pct"] == pytest.approx((0.2733333333333 + 0.2 - 1.1) / 3)
    assert balanced["scores"]["child"]["fixed64_relative_pct"] == pytest.approx(0.01)
    assert equal["winner_id"] == "incumbent"


def test_scale_guard_rejects_fixed64_regression_and_equal_instance_uses_only_mean():
    rows = _panel()
    incumbent = _record(rows, "incumbent", [0] * 128)
    child = _record(rows, "child", [0.02] * 64 + [-1] * 64)

    assert _rank(rows, incumbent, child)["winner_id"] == "incumbent"
    assert _rank(rows, incumbent, child, tolerance=0.02)["winner_id"] == "child"
    assert _rank(rows, incumbent, child, mode="equal_instance")["winner_id"] == "child"


def test_scale_balanced_uses_size_boundaries_and_omits_empty_buckets():
    rows = _panel([150] * 40 + [151] * 8 + [600] * 16)
    incumbent = _record(rows, "incumbent", [0] * 128)
    child = _record(rows, "child", [0] * 64 + [1] * 40 + [-2] * 8 + [-0.5] * 16)

    result = _rank(rows, incumbent, child)
    assert result["winner_id"] == "child"
    assert result["scores"]["child"]["scale_balanced_pct"] == pytest.approx((40 / 104 - 1) / 2)


def test_replay_historical_round_two_selection_without_writing_experiment():
    search = (Path(__file__).resolve().parents[1] /
              "experiments/cef_data_trial/s2025_1123_210721_276698/dyn/search")
    if not (search / "facts.jsonl").is_file():
        pytest.skip("historical run is not installed")
    archive = Archive(search, read_only=True)
    epoch = next(record for record in archive.of("training_epoch") if record["round"] == 2)
    rows = load_json(search / "training_epochs/002.json")["data_manifest"]["train"]
    incumbent, challenger = epoch["incumbent_id"], "step_1:PAB"
    spec = {"mode": "scale_balanced", "fixed64_tolerance_pp": 0.015}
    inputs = (rows, archive.of("measurement"), archive.of("execution"))
    conditions = dict(evaluation_hash=epoch["evaluation_hash"], incumbent_id=incumbent)
    balanced = parent_selection.choose_round_winner(*inputs, **conditions, spec=spec)
    scores = [balanced["scores"][candidate] for candidate in (incumbent, challenger)]
    challenger_scores = scores[1]
    assert [bucket["count"] for bucket in challenger_scores["size_buckets"].values()] == [79, 35, 14]
    assert challenger_scores["fixed64_guard_passed"]
    assert [score["fixed64_relative_pct"] for score in scores] == pytest.approx(
        [-6.242509002393747, -6.239844066036353], abs=1e-12, rel=0)
    assert [score["scale_balanced_pct"] for score in scores] == pytest.approx(
        [-7.324757729430644, -7.325283461217495], abs=1e-12, rel=0)
    assert balanced["winner_id"] == challenger

    equal = parent_selection.choose_round_winner(
        *inputs, **conditions, spec={**spec, "mode": "equal_instance"},
    )
    assert equal["winner_id"] == incumbent


def test_selection_uses_only_complete_valid_execution_ids_bound_to_current_measurements():
    rows = _panel()
    incumbent = _record(rows, "incumbent", [0] * 128)
    invalid = _record(rows, "invalid", [-1] * 128, invalid=3)
    missing = _record(rows, "missing", [-2] * 128)
    missing[0]["execution_ids"].pop()
    foreign = _record(rows, "foreign", [-4] * 128)
    foreign[1][0]["candidate_id"] = "some_other_solver"
    prior = _record(rows, "stale", [-3] * 128, epoch="prior")

    result = _rank(rows, incumbent, invalid, missing, foreign, prior)
    assert result["winner_id"] == "incumbent"
    assert set(result["scores"]) == {"incumbent"}


def test_scale_balanced_keeps_incumbent_on_small_difference_and_takes_best_challenger():
    rows = _panel()
    incumbent = _record(rows, "incumbent", [0] * 128)
    tie = _record(rows, "tie", [-0.9e-9] * 128)
    runner_up = _record(rows, "runner_up", [-1] * 128)
    best = _record(rows, "best", [-1.0000000007] * 128)

    assert _rank(rows, tie, incumbent)["winner_id"] == "incumbent"
    assert _rank(rows, runner_up, incumbent, best, tie)["winner_id"] == "best"


def test_legacy_tolerance_uses_reference_gap_and_thousand_city_subset():
    rows = _panel()
    incumbent = _record(rows, "incumbent", [0] * 128)
    legal = _record(rows, "legal", [-0.25] * 64 + [1] * 48 + [-1] * 16)
    blocked = _record(rows, "blocked", [-1] * 64 + [0] * 48 + [-2] * 16)
    for execution in legal[1][:64]:
        execution["objective"] = 100.01
    for execution in blocked[1][:64]:
        execution["objective"] = 100.02

    result = _rank(rows, incumbent, legal, blocked, mode="legacy_tolerance", tolerance=0.5)
    assert result["winner_id"] == "legal"
    assert result["scores"]["legal"]["original64_gap_pct"] == pytest.approx(0.01)
    assert result["scores"]["legal"]["thousand_relative_pct"] == -1


def test_close_round_freezes_scale_winner_and_its_measurement_evidence(tmp_path):
    engine = AlternatingEngine.__new__(AlternatingEngine)
    engine.config = {"finalization_selection": dict(mode="scale_balanced", fixed64_tolerance_pp=0.015)}
    engine.archive = Archive(tmp_path)
    engine.training_epoch = 1
    engine.eval_hash = "current"
    engine.rows = _panel()
    engine.augmented = False
    engine.selector = None
    engine.adapter = SimpleNamespace(fitness_metric={"name": "relative"})
    engine.completed_iterations = lambda: 1
    engine.archive.add("training_epoch", dict(round=1, incumbent_id="incumbent", evaluation_hash="current"))
    for candidate, scores in (("incumbent", [0] * 128),
                              ("child", [0.01] * 64 + [0.8] * 32 + [0.2] * 16 + [-1.1] * 16)):
        engine.archive.add("candidate", dict(candidate_id=candidate))
        measurement, records = _record(engine.rows, candidate, scores)
        for record in records:
            engine.archive.add("execution", record)
        engine.archive.add("measurement", measurement)

    engine.close_round()
    engine.close_round()

    [result] = engine.archive.of("round_complete")
    assert result["winner"]["candidate_id"] == "child"
    decision = result["finalization_selection"]
    assert decision["winner_id"] == "child"
    assert decision["metric"] == "scale_balanced_pct"
    assert decision["scores"]["child"]["measurement_id"] == "current:child"
    assert engine.best() == result["winner"]


def test_comparison_report_keeps_historical_pab_and_exposes_new_solver_hypothesis(tmp_path):
    engine = AlternatingEngine.__new__(AlternatingEngine)
    engine.config = {}
    engine.archive = Archive(tmp_path)
    for candidate in ("incumbent", "legacy", "child"):
        engine.archive.add("measurement", dict(candidate_id=candidate, config_hash="current",
                                               fitness=1.0, training_group_scores=None))
    conditions = {"config_hash": "current"}
    engine.archive.add("contrast", dict(event_id="history", parent_id="incumbent", tested_conditions=conditions,
                                        variant_ids={"PAB": "legacy"}, diagnostic_comparisons=["legacy"]))
    event = dict(event_id="current", parent_id="incumbent", tested_conditions=conditions,
                 variant_ids={"solver": "child"}, hypothesis="shorter late tours", unified_diff="diff",
                 diagnostic_comparisons=["new"])
    engine.archive.add("contrast", event)

    historical, new = engine.comparison_report()
    assert historical["child"] == "legacy"
    assert historical["diagnostic_comparisons"] == ["legacy"]
    assert "hypothesis" not in historical
    assert (new["hypothesis"], new["unified_diff"]) == ("shorter late tours", "diff")
    assert new["diagnostic_comparisons"] == ["new"]


@pytest.mark.parametrize("promoted", (False, True))
def test_next_round_lists_and_reads_both_formal_sources_and_diff(tmp_path, promoted):
    from cef.data import receipt
    from cef.integrated_data import save_json
    from cef.task_tools import TaskTools
    from cef.tool_agents import _training_materials

    archive = Archive(tmp_path / "search")
    parent = "def solve(instance, time_limit_s, seed):\n    return [0, 1, 2]\n"
    child = parent.replace("[0, 1, 2]", "[0, 2, 1]")
    parent_hash, child_hash = archive.source(parent), archive.source(child)
    feedback = tmp_path / "round.json"
    save_json(feedback, {"comparisons": [dict(parent_source_id="source:" + parent_hash,
        child_source_id="source:" + child_hash, unified_diff="diff", promoted=promoted)]})
    archive.add("round_feedback", dict(artifact=receipt(feedback), artifact_id="round_feedback_001.json"))
    engine = SimpleNamespace(archive=archive, rows=[], eval_hash="next",
                             config=dict(solver_submission_v1=True), adapter=SimpleNamespace(fitness_metric={}))
    tools = TaskTools(tmp_path / "task", _training_materials(engine), None, runtime_v2=True)
    contents = {row["id"] for row in tools.dispatch("list_artifacts", {})["artifacts"]}
    assert {"source:" + parent_hash, "source:" + child_hash, "round_feedback_001.json"} <= contents
    assert tools.dispatch("read_artifact", dict(artifact_id="source:" + child_hash))["content"] == child
    summary = tools.dispatch("read_artifact", dict(artifact_id="round_feedback_001.json"))
    assert '"unified_diff": "diff"' in summary["content"]


def test_new_trial_freezes_same_selection_and_request_contract_in_both_branches(tmp_path):
    from runCEFTSPDataBatch import prepare_branch
    from runCEFTSPDataTrial import build_trial
    from scripts.cef_alternating_launcher import write_json

    shared = tmp_path / "shared"
    config, test = build_trial(shared, workers=2, selection_mode="equal_instance",
                               fixed64_tolerance_pp=0.02, require_paired_evidence=False,
                               algorithm_max_turns=17, data_max_turns=19)
    assert config["finalization_selection"] == dict(mode="equal_instance", fixed64_tolerance_pp=0.02)
    archive = Archive(shared / "search")
    write_json(shared / "search_config.json", config)
    write_json(shared / "test_config.json", test)
    archive.add("manifest", config)
    for candidate in ("incumbent", "child"):
        source = archive.source(candidate)
        archive.add("candidate", dict(candidate_id=candidate, source_hash=source))
        archive.add("measurement", dict(candidate_id=candidate, config_hash="round_1", valid=True))
    archive.add("round_complete", dict(round=1, evaluation_hash="round_1", winner={"source_hash": source}))
    archive.add("round_feedback", dict(round=1))
    Archive(shared / "measurements").add("observation", {"key": "round_1"})

    for arm in ("dynamic", "fixed"):
        folder, branch, _ = prepare_branch(shared, arm)
        assert branch["finalization_selection"] == config["finalization_selection"]
        assert branch["solver_submission_v1"] is True
        assert branch["require_paired_evidence"] is False
        assert branch["algorithm_max_turns"] == 17
        assert branch["data_max_turns"] == 19
        assert Archive(folder / "search").of("manifest") == [branch]


@pytest.mark.parametrize("entry", ("batch", "trial", "research"))
def test_cli_rejects_selection_overrides_on_existing_runs(tmp_path, capsys, entry):
    from runCEFTSPDataBatch import main as batch
    from runCEFTSPDataTrial import main as trial
    from scripts.cef_alternating_launcher import main as alternating

    missing = str(tmp_path / "existing")
    with pytest.raises(SystemExit) as failure:
        if entry == "batch":
            batch([missing, "--selection-mode", "equal_instance"])
        elif entry == "trial":
            trial(["--resume", missing, "--fixed64-tolerance-pp", "0.02"])
        else:
            alternating({"solver_submission_v1": True}, ["--next", missing, "--selection-mode", "equal_instance"])
    assert failure.value.code == 2
    assert "existing run" in capsys.readouterr().err


def test_batch_checks_explicit_selection_mode_before_opening_branch(tmp_path, monkeypatch, capsys):
    import runCEFTSPDataBatch as batch
    from scripts.cef_alternating_launcher import write_json

    write_json(tmp_path / "search_config.json",
               {"finalization_selection": {"mode": "scale_balanced", "fixed64_tolerance_pp": .015}})
    reached = []
    monkeypatch.setattr(batch, "prepare_branch", lambda path, arm: (
        reached.append((path, arm)) or path, {"finalization_selection": {"mode": "scale_balanced"}}, {}))
    monkeypatch.setattr(batch, "schedule", lambda path, target: target)
    with pytest.raises(SystemExit):
        batch.main([str(tmp_path), "--selection-mode", "equal_instance"])
    assert not reached and "frozen" in capsys.readouterr().err
    assert batch.main([str(tmp_path), "--selection-mode", "scale_balanced", "--arm", "fixed"]) == 0
    assert reached == [(tmp_path, "fixed")]
