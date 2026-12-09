from cef.runner import Runner
from cef.tasks import TaskAdapter
from cef.focus import first_descent_receipt

INSTANCE = dict(distance_matrix=[[0, 4, 1, 1], [4, 0, 1, 1],
                                 [1, 1, 0, 4], [1, 1, 4, 0]], reference=4)


def test_host_records_the_first_descent_in_the_same_run_as_the_final_return():
    source = """def _local_search(route):
    return [0, 2, 1, 3], None
def solve(instance, time_limit_s, seed, *, initial_solution=None, observer=None):
    observer(initial_solution)
    route, _ = _local_search(initial_solution)
    return {'solution': route}
"""
    result = Runner(2).case(source, TaskAdapter("tsp"), INSTANCE, 2025,
                            research_request=dict(kind="progress", initial_solution=[0, 1, 2, 3],
                                                  focus_stage="tsp_first_descent"))
    assert result["valid"], result
    receipt = first_descent_receipt(result)
    assert receipt["opening_objective"] == 4
    assert receipt["final_objective"] == 4


def test_ordinary_progress_does_not_resolve_the_focus():
    assert first_descent_receipt(dict(valid=True, objective=4, progress=dict(
        initial_solution_verified=True, phases=[dict(stage="opening", event="phase_end", objective=4)]))) is None


def test_focus_tool_persists_proof_for_the_exact_candidate(tmp_path):
    from types import SimpleNamespace
    from cef.focus import FIRST_DESCENT, focus_delivery
    from test_cef_research_progress import setup

    engine, tools, experiments = setup(tmp_path)
    engine.config['algorithm_focus'] = dict(host_measurement=FIRST_DESCENT, question='First descent?',
                                            thousand_city_cases=['a'])
    tools.enable_research(experiments)
    tools.artifacts['training_cases.json']['value'] = [
        dict(id='a', seed=2025, instance=INSTANCE, reference=4)]
    source = """def _local_search(route):
    return route, None
def solve(instance, time_limit_s, seed, *, initial_solution=None, observer=None):
    route, _ = _local_search(initial_solution)
    return {'solution': route}
"""
    tools.artifacts['parent.py'] = dict(type='text', value=source)
    tools.artifacts['candidate.py'] = dict(type='text', value=source + '\n# Candidate\n')
    report = tools.dispatch('measure_research_focus', dict(candidate_source_id='candidate.py'))
    assert report.get('focus_summary', {}).get('completed') == 1, report
    assert report['focus_summary']['tied'] == 1
    engine.archive.add('training_epoch', dict(round=1, incumbent_id='p'))
    engine.archive.add('research_update', dict(source_hash='other_hash', next_action='change_direction',
        question='Construction?', findings='Test a distinct construction idea.',
        open_questions=['First descent still open.'], evidence_ids=[]))
    candidates = dict(
        p=dict(source_hash=report['reference_source'].split(':')[1]),
        c=dict(source_hash=report['candidate_source'].split(':')[1], evaluation_config_hash=engine.eval_hash),
        other=dict(source_hash='other_hash', evaluation_config_hash=engine.eval_hash))
    view = focus_delivery(SimpleNamespace(config=engine.config, archive=engine.archive,
        candidates=lambda: candidates, training_epoch=1, eval_hash=engine.eval_hash))
    assert [(r['candidate_id'], r['status']) for r in view['candidates']] == [('c','measured'),('other','not_measured')]
    assert view['candidates'][1]['direction_change']['open_questions'] == ['First descent still open.']
