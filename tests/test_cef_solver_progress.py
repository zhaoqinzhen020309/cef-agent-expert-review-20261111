from cef.runner import Runner
from cef.tasks import TaskAdapter

CVRP = dict(distance_matrix=[[0, 1, 2], [1, 0, 1], [2, 1, 0]],
            coordinates=[[0, 0], [1, 0], [2, 0]], demands=[0, 1, 1], capacity=2, reference=4)


def test_cvrp_deadline_preserves_validated_progress():
    source = """import time
def solve(instance, time_limit_s, seed, *, observer=None):
    observer([[1, 2]])
    observer(event='phase_start', stage='polish', planned_stop_s=4)
    while True:
        time.sleep(0.01)
"""
    result = Runner(1).case(source, TaskAdapter("cvrp"), CVRP, 2025,
                            research_request={"kind": "progress"})
    assert result["error"] == "TimeoutError: external solve deadline"
    assert not result["valid"] and result["objective"] is None and result["fitness"] is None
    progress = result["progress"]
    assert progress["termination"] == "deadline"
    assert progress["first_feasible"]["objective"] == 4
    assert progress["best_observed"]["objective"] == 4
    assert progress["open_phases"][0]["stage"] == "polish"


def test_tsp_stage_and_return_are_distinct():
    source = """def solve(instance, time_limit_s, seed, *, observer=None):
    observer([0, 1, 2, 3])
    observer([0, 2, 1, 3], event='phase_end', stage='opening')
    return {'solution': [0, 2, 1, 3]}
"""
    instance = dict(distance_matrix=[[0, 4, 1, 1], [4, 0, 1, 1], [1, 1, 0, 4], [1, 1, 4, 0]], reference=4)
    result = Runner(2).case(source, TaskAdapter("tsp"), instance, 2025,
                            research_request={"kind": "progress"})
    progress = result["progress"]
    assert result["valid"] and result["objective"] == 4
    assert progress["first_feasible"]["objective"] == 10
    assert progress["phases"][0]["objective"] == 4
    assert progress["termination"] == "returned"


def test_legacy_solver_still_scores_with_explicit_missing_progress():
    source = """def solve(instance, time_limit_s, seed):
    return {'solution': [[1, 2]]}
"""
    result = Runner(2).case(source, TaskAdapter("cvrp"), CVRP, 2025,
                            research_request={"kind": "progress"})
    assert result["valid"]
    assert result["progress"]["coverage"] == "observer_unavailable"
    assert result["progress"]["first_feasible"] is None
    assert result["progress"]["termination"] == "returned"


def test_invalid_intermediate_route_does_not_become_evidence_or_score():
    source = """def solve(instance, time_limit_s, seed, *, observer=None):
    observer([[1, 1]])
    return {'solution': [[1, 2]]}
"""
    result = Runner(2).case(source, TaskAdapter("cvrp"), CVRP, 2025,
                            research_request={"kind": "progress"})
    assert result["valid"] and result["objective"] == 4
    assert result["progress"]["first_feasible"] is None
    assert result["progress"]["rejected_events"] == 1


def test_unicode_debug_output_cannot_corrupt_progress_frames():
    source = """def solve(instance, time_limit_s, seed, *, observer=None):
    print(chr(20013))
    observer([[1, 2]])
    return {'solution': [[1, 2]]}
"""
    result = Runner(2).case(source, TaskAdapter("cvrp"), CVRP, 2025,
                            research_request={"kind": "progress"})
    assert result["valid"], result
    assert result["progress"]["first_feasible"]["objective"] == 4


def test_same_start_mismatch_does_not_enter_progress_timing_counts():
    from cef.research_progress import paired_view

    a=dict(id="a",valid=True,objective=8,
           progress=dict(initial_solution_verified=True,first_feasible=dict(objective=8),
                         checkpoints=[dict(at_s=1,objective=8)]))
    b=dict(id="a",valid=False,objective=None,
           progress=dict(initial_solution_verified=False,first_feasible=dict(objective=7),
                         checkpoints=[dict(at_s=1,objective=7)]))
    report=paired_view(dict(cases=[a],conditions=dict(common_start=True)),dict(cases=[b]))
    assert report["progress_summary"]["unmatched_starts"]==1
    assert report["progress_summary"]["checkpoints"]==[]


def test_compare_sources_archives_live_deadline_evidence_for_future_planning(tmp_path):
    from cef.research_progress import progress_view
    from test_cef_research_progress import setup

    engine, tools, _ = setup(tmp_path)
    engine.config["task"] = "cvrp"
    engine.adapter = TaskAdapter("cvrp")
    engine.runner = Runner(2)
    tools.artifacts["training_cases.json"]["value"] = [
        dict(id=key, seed=2025, instance=CVRP, reference=4) for key in ("a", "b")
    ]
    tools.artifacts["parent.py"]["value"] = (
        "def solve(instance, time_limit_s, seed, *, observer=None):\n"
        "    observer([[1, 2]])\n    return {'solution': [[1, 2]]}\n"
    )
    tools.artifacts["late.py"] = dict(type="text", value="""import time
def solve(instance, time_limit_s, seed, *, observer=None):
    observer([[1, 2]])
    observer(event='phase_start', stage='polish', planned_stop_s=4)
    while True:
        time.sleep(0.01)
""")
    args = dict(reference_source_id="parent.py", candidate_source_id="late.py",
                instance_ids=["a"], question="Did it have a solution before timeout?",
                progress=True, time_limit_s=1)
    result = tools.dispatch("compare_sources", args)
    assert "progress_summary" in result, result
    assert result["progress_summary"]["candidate_deadlines_with_feasible"] == 1, result
    assert result["valid_pairs"] == 0
    assert result["cases"][0]["candidate_objective"] is None
    assert result["cases"][0]["progress"]["candidate"]["open_phases"][0]["stage"] == "polish"
    previous = progress_view(engine.archive)["solver_progress_comparisons"]
    assert previous[0]["artifact_id"] == result["artifact_id"]
    assert tools._material(result["artifact_id"])[0] == "json"
    count = len(engine.archive.of("measurement"))
    assert tools.dispatch("compare_sources", args)["progress_summary"] == result["progress_summary"]
    assert len(engine.archive.of("measurement")) == count
    continued = tools.dispatch("continue_comparison",
                               dict(comparison_id=result["artifact_id"], instance_ids=["b"], question="Coverage"))
    assert continued["progress_summary"]["candidate_deadlines_with_feasible"] == 2, continued
