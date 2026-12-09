from cef.task_tools import TaskTools


def test_large_training_panel_is_recoverable_and_small_id_selection_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("cef.task_tools.ANALYSIS_MAX_MATRIX_VALUES", 5, raising=False)
    cases = [dict(id=case, seed=2025, instance={"distance_matrix": [[0, 1], [1, 0]]})
             for case in ("a", "b")]
    tools = TaskTools(tmp_path, {"training_cases.json": {"type": "json", "value": cases}},
                      lambda path: None, runtime_v2=True)
    call = dict(input_artifact_ids=["training_cases.json"],
                code="result = [case['id'] for case in inputs['training_cases.json']]")
    rejected = tools.dispatch("run_python", call)
    assert rejected["ok"] is False and "inspect_training_cases" in rejected["error"]
    result = tools.dispatch("run_python", dict(call, parameters={"training_instance_ids": ["b"]}))
    assert result["ok"] is True and result["result"] == ["b"]
