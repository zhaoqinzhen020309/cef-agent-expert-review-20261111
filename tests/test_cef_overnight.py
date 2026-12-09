import pytest

from cef.patch import digest
from cef.store import Archive


def test_dry_run_creates_no_directory_and_validates_worker_commands(tmp_path, monkeypatch, capsys):
    import runCEFOvernightV1 as overnight

    output = tmp_path / "experiments" / "cef_v1_trial"
    monkeypatch.setattr(overnight, "ROOT", tmp_path)
    monkeypatch.setattr(overnight, "OUTPUT", output)
    assert overnight.main(["--dry-run"]) == 0
    assert not output.exists()
    assert capsys.readouterr().out.count("--_worker") == 4
    with pytest.raises(SystemExit):
        overnight.main(["--dry-run", "--step", "2"])
    assert overnight.main(["--dry-run", "--run-dir", str(tmp_path / "history")]) == 1


@pytest.mark.parametrize(("effort", "sampling"), (
    ("low", {"thinking": {"type": "enabled"}, "reasoning_effort": "low"}),
    ("off", {"thinking": {"type": "disabled"}}),
))
def test_algorithm_thinking_is_explicit_and_cannot_change_on_resume(tmp_path, monkeypatch, capsys,
                                                                 effort, sampling):
    import json
    import runCEFOvernightV1 as overnight

    output = tmp_path / "experiments" / "cef_v1_trial"
    monkeypatch.setattr(overnight, "ROOT", tmp_path)
    monkeypatch.setattr(overnight, "OUTPUT", output)
    folder = output / "run"
    assert overnight.main(["--dry-run", "--run-dir", str(folder), "--algorithm-thinking", effort]) == 0
    assert f"algorithm thinking={effort}" in capsys.readouterr().out
    assert overnight.algorithm_sampling(effort) == sampling
    folder.mkdir(parents=True)
    (folder / overnight.MARKER).write_text(json.dumps(overnight.frozen_profile(effort)), encoding="utf-8")
    assert overnight.main(["--dry-run", "--run-dir", str(folder), "--step", "2"]) == 0
    assert f"algorithm thinking={effort}" in capsys.readouterr().out
    assert overnight.main(["--dry-run", "--run-dir", str(folder), "--algorithm-thinking", "high"]) == 1
    assert "frozen" in capsys.readouterr().err


def test_benchmark_plan_includes_rejected_candidate_and_dedupes_winner(tmp_path):
    from runCEFOvernightV1 import benchmark_plan

    archive = Archive(tmp_path / "search")
    parents = ("seed", "challenger")
    ids = {label: archive.source(f"# {label}\n") for label in parents}
    for label, source_hash in ids.items():
        archive.add("candidate", dict(candidate_id=label, source_hash=source_hash))
    archive.add("round_complete", dict(round=1, evaluation_hash="epoch1",
                                       winner=dict(candidate_id="seed", source_hash=ids["seed"])))
    archive.add("contrast", dict(tested_conditions=dict(config_hash="epoch1"),
                                 variant_ids=dict(solver="challenger"),
                                 source_hashes=dict(solver=ids["challenger"])))
    plan, sources = benchmark_plan(tmp_path, phases=(("shared", "", (1,)),))
    assert plan[0]["candidate"]["source_hash"] == ids["challenger"]
    assert plan[0]["incumbent"]["source_hash"] == ids["seed"]
    assert sources == {source_hash: f"# {label}\n" for label, source_hash in ids.items()}


def test_step_four_resumes_at_unfinished_case_without_rerunning_cases(tmp_path, monkeypatch):
    from cef import round_benchmark

    cases = [dict(id=f"case{i}", reference=10, evaluation_metric="example") for i in range(3)]
    test = dict(instances=cases, test_repeats=1, evaluation_seeds={f"case{i}:0": 2025 for i in range(3)})
    config = dict(solver_time_limit_s=60, evaluation_workers=1)
    monkeypatch.setattr(round_benchmark, "audit_test", lambda *args: None)
    monkeypatch.setattr(round_benchmark.TaskAdapter, "load", lambda self, row: row)
    calls = []

    def case(self, source, adapter, row, seed):
        calls.append(row["id"])
        return dict(valid=True, objective=11, solution=[0, 1, 2])

    monkeypatch.setattr(round_benchmark.Runner, "case", case)
    source = "def solve(instance, time_limit_s, seed): return [0, 1, 2]\n"
    assert round_benchmark.evaluate_snapshot(source, config, test, tmp_path,
                                             stop_requested=lambda: len(calls) >= 1) is None
    assert calls == ["case0"]
    (tmp_path / "case1_0.started").write_text("started", encoding="utf-8")
    result = round_benchmark.evaluate_snapshot(source, config, test, tmp_path, retry_interrupted=True)
    assert calls == ["case0", "case1", "case2"]
    assert result["count"] == 3 and result["source_hash"] == digest(source)
    assert list(tmp_path.glob("case1_0.started.interrupted.*"))
    assert round_benchmark.evaluate_snapshot(source, config, test, tmp_path) == result
    assert len(calls) == 3


def test_external_metrics_use_manifest_size_even_for_invalid_cases():
    from runCEFOvernightV1 import benchmark_metrics

    ids = ("a", "b", "c", "d", "e")
    result = dict(valid=False, count=5, mean_gap_pct=None,
                  cases=[dict(instance_id=i, gap_pct=g) for i, g in zip(ids, (1, 3, 5, None, 7))])
    test = dict(instances=[dict(id=i, n=n) for i, n in zip(ids, (199, 200, 499, 500, 1000))])
    output = benchmark_metrics(result, test)
    assert list(output["by_city_count"]) == ["<200", "200-499", "500-999", ">=1000"]
    assert output["by_city_count"]["200-499"]["mean_gap_pct"] == 4
    assert output["by_city_count"]["500-999"] == dict(count=1, valid_count=0, mean_gap_pct=None)


def test_completed_training_is_skipped_before_model_or_data_setup(tmp_path, monkeypatch):
    import runCEFOvernightV1 as overnight

    archive = Archive(tmp_path / "dyn" / "search")
    for round_number in range(1, 5):
        archive.add("round_complete", dict(round=round_number))

    def unexpected(*args, **kwargs):
        pytest.fail("completed rounds must return before training")

    monkeypatch.setattr(overnight, "train", unexpected)
    assert overnight.train_step(tmp_path, 2) == 0


def test_supervisor_logs_each_stage_and_stops_on_failure(tmp_path, monkeypatch):
    import runCEFOvernightV1 as overnight

    calls = []

    class Process:
        def __init__(self, command, **kwargs):
            step = int(command[command.index("--step") + 1])
            calls.append(step)
            self.stdout = [f"worker {step}\n"]
            self.status = 1 if step == 2 else 0

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def wait(self):
            return self.status

    monkeypatch.setattr(overnight.subprocess, "Popen", Process)
    folder = tmp_path / "run"
    assert overnight.supervise(folder, (1, 2, 3, 4)) == 1
    assert calls == [1, 2]
    log = (folder / "overnight.log").read_text(encoding="utf-8")
    assert "worker 1" in log and "Step 2 stopped" in log
    assert not (folder / "owner.lock").exists()
