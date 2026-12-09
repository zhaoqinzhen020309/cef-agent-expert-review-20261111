import json
from pathlib import Path

import pytest

from cef.alternating import AlternatingEngine
from cef.patch import digest
from cef.store import Archive
from cef.tool_agents import run_algorithm_task
from test_cef_integrated import small_fixture
from test_cef_tool_agents import NativeFake


SOURCE = """def solve(instance, time_limit_s, seed, *, initial_solution=None, observer=None):
    route = list(range(len(instance['distance_matrix'])))
    if initial_solution is not None:
        route = list(initial_solution)
    if observer is not None:
        observer(route)
    return {'solution': route}
"""
HYPOTHESIS = dict(question='Does one pivot relocation reduce length?',
                  mechanism='Move the second city after the third.',
                  expected_effect='A shorter closed tour on representative training cases.')


def measured_engine(tmp_path, **settings):
    config, _ = small_fixture(tmp_path, rounds=1)
    config.update(agent_tool_loop_v1=True, agent_task_runtime_v2=True,
                  research_workflow_tools_v1=True, measured_research_loop_v1=True,
                  solver_submission_v1=True, **settings)
    config['common_start_probe'] = False
    rows = config['data_manifest']['train']
    template = rows[0]
    for n in range(4 - len(rows)):
        rows.append(dict(template, id=f'extra_{n}'))
    config['evaluation_seed_manifest'] = {row['id']: 2025 for row in rows}
    engine = AlternatingEngine(config, None)
    engine.register('warm_start', SOURCE)
    engine.ledger.reserve('parent', len(rows))
    engine.evaluate({'P': 'warm_start'}, 'parent', 'parent')
    engine.ledger.release('parent')
    engine.archive.add('training_epoch', dict(round=1, incumbent_id='warm_start'))
    return engine


def candidate_args(**extra):
    return dict(parent_id='warm_start', parent_hash=digest(SOURCE), hypothesis=HYPOTHESIS,
                evidence_ids=[], **extra)


@pytest.mark.parametrize('formatting_changed', (False, True))
def test_whole_source_gate_rejects_then_accepts_real_pair_and_archives_diff(tmp_path, formatting_changed):
    engine = measured_engine(tmp_path)
    candidate = SOURCE.replace("    if observer is not None:", "    route[1], route[2] = route[2], route[1]\n    if observer is not None:")
    args = candidate_args(source_id='candidate.py')
    final_args = candidate_args(source=candidate.replace('\n', '  \r\n')) if formatting_changed else args
    model = NativeFake([
        ('write_file', dict(relative_path='candidate.py', content=candidate)),
        ('submit_solver_candidate', final_args),
        ('compare_sources', dict(reference_source_id='parent.py', candidate_source_id='candidate.py',
                                 instance_ids=[row['id'] for row in engine.rows],
                                 question='Does the relocated city improve this training panel?')),
        ('submit_solver_candidate', final_args),
    ])
    decision = run_algorithm_task(engine, model, 'planner', engine.state(), 'step_0:planner')
    assert 'compare_sources' in json.loads(model.messages[2][-1]['content'])['error']
    assert engine.archive.of('research_comparison')[-1]['valid_pairs'] == 4
    assert decision['candidate_source_id'] == 'source:' + digest(candidate)
    engine.package(decision, 'step_0')
    submission, = engine.archive.of('solver_submission')
    assert submission['hypothesis'] == HYPOTHESIS
    assert '+    route[1], route[2]' in submission['unified_diff']
    event, = engine.archive.of('contrast')
    assert event['unified_diff'] == submission['unified_diff']
    assert event['variant_ids'] == {'solver': 'step_0:solver'}
    assert engine.comparison_report()[-1]['unified_diff'] == submission['unified_diff']


def test_gate_off_allows_inline_source_but_rejects_cosmetic_changes(tmp_path):
    engine = measured_engine(tmp_path, require_paired_evidence=False)
    candidate = SOURCE.replace('list(range(', 'sorted(range(')
    model = NativeFake([
        ('submit_solver_candidate', candidate_args(source=SOURCE + '\n# comment only\n')),
        ('submit_solver_candidate', candidate_args(source=candidate)),
    ])
    decision = run_algorithm_task(engine, model, 'planner', engine.state(), 'step_0:planner')
    assert 'executable' in json.loads(model.messages[1][-1]['content'])['error']
    assert decision['candidate_source_id'] == 'source:' + digest(candidate)


def test_new_preflight_requires_native_complete_source(tmp_path, monkeypatch):
    from cef import preflight

    class NativeOnly:
        def __init__(self, config, archive, ledger):
            pass

        def exchange(self, messages, tools, role):
            assert role == 'planner'
            assert [tool['function']['name'] for tool in tools] == ['write_file']
            args = json.dumps(dict(relative_path='solver.py', content=SOURCE))
            return dict(message=dict(tool_calls=[dict(function=dict(name='write_file', arguments=args))]))

    monkeypatch.setattr(preflight, 'Model', NativeOnly)
    config = dict(task='tsp', solver_submission_v1=True, stop_rule='iterations', max_llm_tokens=None,
                  max_output_tokens=8192, request_timeout_s=1, preflight_dir=str(tmp_path / 'preflight'))
    report = preflight.preflight(config)
    assert report['passed'] and report['source_hash'] == digest(SOURCE)
    assert preflight.receipt_matches(config, report)
    assert not preflight.receipt_matches(config, dict(report, identity=preflight.identity(
        dict(config, solver_submission_v1=False))))


def test_historical_snapshot_readers_accept_original_records():
    from cef.round_benchmark import load_snapshot_result
    from cef.research_progress import candidate_comparisons, progress_view
    from cef.ledger import BudgetLedger

    root = (Path(__file__).resolve().parents[1] /
            'experiments/cef_data_trial/s2025_1123_210721_276698')
    if not root.is_dir():
        pytest.skip('historical run is not installed')
    archive = Archive(root/'search', read_only=True)
    candidate = archive.of('candidate')[-1]
    assert candidate['variant'] == 'PAB'
    assert BudgetLedger(archive, {}, enforce_limits=False).used('llm_requests') == 23
    assert progress_view(archive)['candidates']
    assert digest(archive.read_source(candidate['source_hash'])) == candidate['source_hash']
    assert candidate_comparisons(archive.of('research_comparison'), candidate['source_hash'],
                                 candidate['parent_id'], candidate['evaluation_config_hash']) == []
    result = load_snapshot_result(root/'round_benchmarks/001')
    assert result['valid'] and result['count'] == 60
    assert result['mean_gap_pct'] == pytest.approx(.40876813905967574)
    with pytest.raises(PermissionError):
        archive.add('test', {})
