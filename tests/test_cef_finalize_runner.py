import random

from cef.runner import Runner
from cef.seeds import tsp
from cef.tasks import TaskAdapter


INSTANCE = {
    'distance_matrix': [[0, 1, 5, 1], [1, 0, 1, 5], [5, 1, 0, 1], [1, 5, 1, 0]],
    'reference': 4,
}


def test_near_limit_large_output_survives_ipc_wait():
    source = """import time
import numpy as np

def solve(instance, time_limit_s, seed):
    deadline = time.monotonic() + 0.98 * time_limit_s
    payload = list(np.zeros(450000, dtype=np.int64))
    time.sleep(max(0, deadline - time.monotonic()))
    return {'solution': [0, 1, 2, 3], 'padding': payload}
"""
    limit = 0.5
    result = Runner(limit).case(source, TaskAdapter('tsp'), INSTANCE, 2025)

    assert result['valid'], result
    assert result['objective'] == 4
    assert 0.4 <= result['solver_elapsed'] <= limit + 0.25
    assert result['observed_wait_s'] > limit + 0.05
    assert result['observed_wait_s'] - result['solver_elapsed'] > 0.05
    assert result['elapsed'] == result['solver_elapsed']


def test_solver_elapsed_excludes_candidate_module_setup():
    source = """import time
time.sleep(0.3)

def solve(instance, time_limit_s, seed):
    return {'solution': [0, 1, 2, 3]}
"""
    result = Runner(1).case(source, TaskAdapter('tsp'), INSTANCE, 2025)

    assert result['valid'], result
    assert 0 <= result['solver_elapsed'] < 0.1
    assert result['observed_wait_s'] >= 0.3


def test_solver_elapsed_within_deadline_tolerance_is_scored():
    source = """import time

def solve(instance, time_limit_s, seed):
    time.sleep(time_limit_s + 0.12)
    return {'solution': [0, 1, 2, 3]}
"""
    limit = 0.2
    result = Runner(limit).case(source, TaskAdapter('tsp'), INSTANCE, 2025)

    assert result['valid'], result
    assert limit < result['solver_elapsed'] <= limit + 0.25


def test_fixed_loop_is_killed_when_cleanup_grace_expires():
    source = """import time

def solve(instance, time_limit_s, seed):
    while True:
        time.sleep(0.01)
"""
    limit = 0.2
    runner = Runner(limit)
    result = runner.case(source, TaskAdapter('tsp'), INSTANCE, 2025)

    assert result['error'] == 'TimeoutError: external solve deadline', result
    assert not result['valid']
    assert result['solver_elapsed'] is None
    assert result['elapsed'] == result['observed_wait_s']
    assert limit + 1.8 <= result['observed_wait_s'] <= limit + 2.3
    assert result['wallclock_s'] - result['overhead_s'] <= limit + 2.5
    assert Runner(60).completion_wait_s == 3


def test_tsp_seed_observes_given_tour_and_incumbent_without_mutating_input():
    initial = [0, 2, 1, 3]
    snapshot = random.getstate()
    observed = []
    normal = tsp.solve(INSTANCE, 1, 2025)
    result = tsp.solve(INSTANCE, 1, 2025, initial_solution=initial, observer=observed.append)

    assert initial == [0, 2, 1, 3]
    assert observed[0] == initial
    assert observed[-1] == result['solution']
    objective = TaskAdapter('tsp').objective
    assert objective(INSTANCE, result['solution']) < objective(INSTANCE, initial)
    assert normal == {'solution': [0, 1, 2, 3]}
    assert random.getstate() == snapshot


def test_compare_sources_records_both_seed_traces(tmp_path):
    from cef.engine import Engine
    from cef.task_experiments import TaskExperiments
    from cef.task_tools import TaskTools

    row = dict(id='a', seed=2025, instance=INSTANCE)
    engine = Engine(dict(run_dir=str(tmp_path / 'search'), task='tsp',
                         data_manifest=dict(train=[row]), evaluation_seed_manifest={'a': 2025},
                         solver_time_limit_s=1, max_case_runs=2, max_wallclock_s=30,
                         max_llm_requests=0, max_llm_tokens=0, max_analysis_seconds=30), None)
    seed_source = engine.adapter.seed_source()
    materials = {
        'parent.py': dict(type='text', value=seed_source),
        'second.py': dict(type='text', value=seed_source + '\n# Independent source identity'),
        'training_cases.json': dict(type='json', value=[row]),
    }
    tools = TaskTools(tmp_path / 'task', materials, lambda _: {}, runtime_v2=True)
    tools.enable_research(TaskExperiments(engine, tools))
    args = dict(reference_source_id='parent.py', candidate_source_id='second.py',
                instance_ids=['a'], question='Do both runs retain a solver trace?', record_progress=True)

    report = tools.dispatch('compare_sources', args)

    assert report.get('valid_pairs') == 1, report
    assert report['progress_summary']['both_observed'] == 1
    rows = engine.archive.of('experimental_execution')
    assert len(rows) == 2
    assert all(row['research_kind'] == 'progress' and row['trace'] for row in rows)
    for row in rows:
        assert row['trace'][-1]['solution'] == row['solution']
        assert row['trace'][-1]['elapsed_s'] == row['solver_elapsed']
