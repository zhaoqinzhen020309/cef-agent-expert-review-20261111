from pathlib import Path

import pytest

from cef.store import Archive
from runCEFTSPDataBatch import schedule
from runCEFTSPDataTrial import build_trial


def test_target_is_absolute_idempotent_and_can_extend_after_completion(tmp_path):
    archive = Archive(tmp_path / "search")
    archive.add("round_complete", {"round": 1, "winner": {"fitness": -1.0}})
    archive.add("manual_step_requested", {"target_round": 1})

    assert schedule(tmp_path, 4) == 1
    assert schedule(tmp_path, 4) == 1
    with pytest.raises(ValueError, match="pending"):
        schedule(tmp_path, 5)
    assert Archive(archive.root).of("manual_step_requested") == [
        {"target_round": 1}, {"target_round": 4}]

    archive = Archive(archive.root)
    for number in (2, 3, 4):
        archive.add("round_complete", {"round": number, "winner": {"fitness": -float(number)}})
    assert schedule(tmp_path, 4) == 4
    assert schedule(tmp_path, 5) == 4
    with pytest.raises(ValueError, match="precedes"):
        schedule(tmp_path, 3)


def test_main_requests_training_once_without_testing(monkeypatch, tmp_path):
    import runCEFTSPDataBatch as batch

    config, test = build_trial(tmp_path / "shared", 4)
    folder = tmp_path / "shared" / "dyn"
    archive = Archive(folder / "search")
    archive.add("round_complete", {"round": 1, "winner": {"fitness": -1.0}})
    monkeypatch.setattr(batch, "prepare_branch", lambda path, arm: (folder, config, test))
    calls = []

    def run(config_arg, test_arg, active, resume, **kwargs):
        calls.append((config_arg is config, test_arg is test, active, resume, kwargs))
        archive = Archive(active / "search")
        assert archive.of("manual_step_requested")[-1] == {"target_round": 4}
        for number in (2, 3, 4):
            archive.add("round_complete", {"round": number, "winner": {"fitness": -float(number)}})
        return {"status": "paused", "rounds": 4}

    monkeypatch.setattr(batch, "run_folder", run)
    assert batch.main([str(tmp_path / "shared"), "--until", "4"]) == 0
    assert batch.main([str(tmp_path / "shared"), "--until", "4"]) == 0
    assert calls == [(True, True, folder, True, {})]
    assert not (folder / "round_benchmarks").exists()

