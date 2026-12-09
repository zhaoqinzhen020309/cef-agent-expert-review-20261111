from pathlib import Path

import pytest

from cef.alternating import AlternatingEngine
from cef.config import load_json
from cef.data import receipt
from cef.patch import digest
from cef.research_policy import ResearchProgram
from cef.store import Archive
from scripts.cef_alternating_launcher import write_json

from runCEFTSPDataTrial import PANEL, build_trial, fork_arms, summarize


def test_shared_configuration_starts_from_weak_solver_with_both_training_groups(tmp_path):
    config, test = build_trial(tmp_path / "shared", workers=4)
    assert Path(config["warm_start_source"]).as_posix().endswith("/cef/seeds/tsp.py")
    assert config["manual_rounds"] is True
    assert not config.get("fixed_training_panel") and not config.get("parent_selection_trial")
    assert not config.get("terminal_selection")
    assert len(test["instances"]) == 60
    assert len(config["data_manifest"]["train"]) == 128
    assert all("training_baseline" not in row for row in config["data_manifest"]["train"])
    legacy = load_json(PANEL)
    assert all("training_baseline" in row for row in legacy["train"])
    trial_panel = load_json(config["data_manifest"]["supplement_manifest"]["path"])
    assert trial_panel["train"] == [{key: value for key, value in row.items() if key != "training_baseline"}
                                    for row in legacy["train"]]
    assert trial_panel["rule_bundle"] == legacy["rule_bundle"]
    assert "calibration_solver" not in trial_panel and "evaluation_record" not in trial_panel
    assert config["evaluation_workers"] == 4
    program = ResearchProgram(config["data_policy_source"]["source"], kind="data")
    assert program.invoke("select_sources", "warm", [], []) == []


def test_fork_copies_one_completed_round_and_enables_only_dynamic_data_search(tmp_path):
    shared = tmp_path / "shared"
    config, test = build_trial(shared, workers=4)
    search = Archive(shared / "search")
    search.add("manifest", config)
    write_json(shared / "search_config.json", config)
    write_json(shared / "test_config.json", test)
    parent = search.source("def solve(instance, time_limit_s, seed): return [0, 1, 2]\n")
    child = search.source("def solve(instance, time_limit_s, seed): return [0, 2, 1]\n")
    search.add("candidate", dict(candidate_id="warm_start", source_hash=parent))
    search.add("candidate", dict(candidate_id="step_0:PAB", source_hash=child))
    search.add("charge", dict(resource="llm_requests", amount=31))
    with pytest.raises(ValueError, match="round"):
        fork_arms(shared)
    epoch_path = shared / "epoch.json"
    write_json(epoch_path, dict(round=1, solver_seed=2025, data_manifest=config["data_manifest"]))
    engine = AlternatingEngine(config, None)
    search = engine.archive
    epoch = dict(round=1, incumbent_id="warm_start", artifact=receipt(epoch_path))
    engine.activate(epoch)
    epoch["evaluation_hash"] = engine.eval_hash
    search.add("training_epoch", epoch)
    for name, score in (("warm_start", 0), ("step_0:PAB", -1)):
        search.add("measurement", dict(candidate_id=name, config_hash=engine.eval_hash, valid=True,
                                       fitness=score, training_group_scores=dict(original=score, supplement=score)))
    winner = dict(candidate_id="step_0:PAB", source_hash=child)
    search.add("round_complete", dict(round=1, evaluation_hash=engine.eval_hash, winner=winner))
    search.add("round_feedback", dict(round=1, winner=winner))
    common_hash = digest(search.path.read_text(encoding="utf-8"))
    for folder in fork_arms(shared):
        archive = Archive(folder / "search")
        arm = load_json(folder / "search_config.json")
        assert archive.of("manifest") == [arm]
        assert arm["max_iterations"] == 3 and not arm["manual_rounds"]
        assert arm["research_policy_source"] == config["research_policy_source"]
        assert arm["data_manifest"] == config["data_manifest"]
        assert archive.read_source(child) == search.read_source(child)
        assert archive.of("round_complete") == search.of("round_complete")
        assert archive.of("round_feedback") == search.of("round_feedback")
        assert load_json(folder / "test_config.json") == test
        resumed = AlternatingEngine(arm, None)
        assert resumed.training_epoch == 1
        assert resumed.best()["source_hash"] == child
        program = ResearchProgram(arm["data_policy_source"]["source"], kind="data")
        expected = [] if folder.name == "fixed" else [child, parent]
        assert program.invoke("select_sources", child, [dict(source_hash=parent)], []) == expected
    assert digest(search.path.read_text(encoding="utf-8")) == common_hash
    assert len(fork_arms(shared)) == 2


def test_summary_reports_same_protocol_and_both_external_scores(tmp_path):
    common = tmp_path
    arms = []
    for label, gap in (("fixed", 0.7), ("dynamic", 0.4)):
        path = common / label
        archive = Archive(path / "search")
        archive.add("manifest", {})
        archive.add("round_complete", dict(round=3, winner=dict(source_hash=label)))
        for number in (2, 3):
            archive.add("data_round_complete", dict(round=number, selection=dict(selected="new" if label=="dynamic" else "old")))
        arm = dict(best=dict(source_hash=label), test=dict(valid=True,count=60,mean_gap_pct=gap,
            source_hash=label,cases=[dict(instance_id=str(i), solution=list(range(1000 if i<15 else 3)), gap_pct=gap)
                                    for i in range(60)]))
        arms.append((path,arm))
    result = summarize(common, arms)
    assert result["dynamic_minus_fixed_gap_pp"] == pytest.approx(-0.3)
    assert result["arms"]["dynamic"]["thousand_city"]["mean_gap_pct"] == pytest.approx(0.4)
    assert result["arms"]["dynamic"]["data_selection"] == [
        dict(round=2, selected="new"),dict(round=3, selected="new")]
    assert (common / "comparison_summary.json").is_file()

