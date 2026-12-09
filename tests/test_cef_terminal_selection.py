import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cef.store import Archive, canonical
from cef.patch import digest
from cef.data import receipt
from cef.tasks import TaskAdapter
from cef.ledger import BudgetLedger
from cef.runner import Runner


def row(name, scale, group='supplement'):
    return dict(id=name, split='train', training_group=group,
                instance=dict(distance_matrix=[[0, scale, scale], [scale, 0, scale], [scale, scale, 0]],
                              reference=3 * scale))


def fixture(tmp_path):
    from cef.terminal_selection import TerminalSelector
    archive = Archive(tmp_path / 'search')
    original = row('original', 1, 'original')
    config = dict(task='tsp', terminal_selection=dict(count=2, seed=2025),
                  data_manifest=dict(train=[original]), evaluation_seed_manifest={'original': 2025},
                  solver_time_limit_s=1, memory_mb=128, evaluation_workers=1,
                  diagnostic_run=True, console_progress=False)
    for i, source in enumerate(('old', 'latest', 'invalid')):
        h = archive.source('# ' + source + '\ndef solve(instance,time_limit_s,seed):\n    return {"solution":[0,1,2]}\n')
        archive.add('candidate', dict(candidate_id=source, source_hash=h))
        archive.add('measurement', dict(candidate_id=source, valid=i != 2, config_hash='epoch1'))
    # Source alias must not become another competitor.
    archive.add('candidate', dict(candidate_id='old_alias', source_hash=archive.of('candidate')[0]['source_hash']))
    archive.add('measurement', dict(candidate_id='old_alias', valid=True, config_hash='epoch1'))
    for n in (1, 2):
        data = dict(train=[original, row('challenge_' + str(n), n + 1)])
        path = tmp_path / ('epoch' + str(n) + '.json')
        path.write_text(canonical(dict(round=n, data_manifest=data)), encoding='utf-8')
        archive.add('training_epoch', dict(round=n, artifact=receipt(path), evaluation_hash='epoch' + str(n)))
        archive.add('round_complete', dict(round=n))
    config['run_dir'] = str(archive.root)
    engine = SimpleNamespace(config=config, frozen_config=copy.deepcopy(config), archive=archive,
                             adapter=TaskAdapter('tsp'), runner=Runner(1, 128), workers=1,
                             ledger=BudgetLedger(archive, {}, enforce_limits=False),
                             research=None, shared_measurements=None, training_epoch=2)
    def case(source, adapter, instance, seed, on_started=None, **kwargs):
        if on_started: on_started()
        gap = 1. if '# old' in source else 5.
        return dict(valid=True, objective=instance['reference'] * (1 + gap / 100),
                    fitness=gap, started=True, elapsed=.001)
    engine.runner.case = case
    return engine, TerminalSelector(engine)


def test_common_selection_reconsiders_old_epoch_and_deduplicates_sources(tmp_path):
    engine, selector = fixture(tmp_path)
    result = selector.select()
    assert result['winner']['candidate_id'] == 'old'
    assert len(result['scores']) == 2
    assert result['winner']['selection_score'] == pytest.approx(1.)
    assert result['pool_count'] == 2
    assert result['sample_count'] == 2
    assert not engine.archive.of('provider_request')


def test_resume_reuses_frozen_sample_and_actual_executions(tmp_path):
    engine, selector = fixture(tmp_path)
    first = selector.select()
    charges = len(engine.archive.of('charge'))
    with patch.object(engine.runner, 'case', side_effect=AssertionError('must reuse')):
        second = selector.select()
    assert second == first
    assert len(engine.archive.of('charge')) == charges
    assert charges == 6  # two sources, one original and two common challenges


def test_reused_epoch_does_not_inflate_challenge_weight(tmp_path):
    engine, selector = fixture(tmp_path)
    epochs = engine.archive.of('training_epoch')
    prior = Path(epochs[0]['artifact']['path']).read_text()
    path = tmp_path / 'epoch3.json'
    import json
    data = json.loads(prior); data['round'] = 3
    path.write_text(canonical(data))
    engine.archive.add('training_epoch', dict(round=3, artifact=receipt(path), evaluation_hash='epoch3'))
    engine.archive.add('round_complete', dict(round=3))
    engine.training_epoch = 3
    assert selector.select()['pool_count'] == 2


def test_sample_seed_and_content_not_candidate_scores_define_shared_sample(tmp_path):
    engine, selector = fixture(tmp_path)
    engine.config['terminal_selection']['count'] = 1
    from cef.terminal_selection import TerminalSelector
    selector = TerminalSelector(engine)
    result = selector.select()
    assert result['sample_count'] == 1
    identities = {tuple(s['sample_ids']) for s in result['scores']}
    assert len(identities) == 1


def test_pending_round_cannot_be_selected(tmp_path):
    engine, selector = fixture(tmp_path)
    engine.archive.add('manual_step_requested', dict(target_round=3))
    with pytest.raises(ValueError, match='completed round'):
        selector.select()


def test_invalid_on_common_sample_is_recorded_but_not_promoted(tmp_path):
    engine, selector = fixture(tmp_path)
    case = engine.runner.case
    def failing(source, *args, **kwargs):
        if '# old' in source:
            if kwargs.get('on_started'): kwargs['on_started']()
            return dict(valid=False, objective=None, error='solver failed', started=True, elapsed=.001)
        return case(source, *args, **kwargs)
    engine.runner.case = failing
    result = selector.select()
    assert result['winner']['candidate_id'] == 'latest'
    assert any(not s['valid'] for s in result['scores'])


def test_new_entry_uses_terminal_sampling_not_independent_fixed_panel(tmp_path):
    from runCEFAuto import CONFIG
    from scripts.cef_alternating_launcher import build_auto_config
    c, _ = build_auto_config(CONFIG, tmp_path / 'run', 2025)
    assert not c.get('stable_selection')
    assert c['terminal_selection'] == dict(count=64, seed=2025)


def test_selection_modes_cannot_be_combined():
    from cef.config import validate
    with pytest.raises(ValueError, match='selection modes'):
        validate(dict(task='tsp', alternating_agents=True,
                      terminal_selection=dict(count=64, seed=2025), stable_selection={'anything': True}))


def test_manual_finish_selects_historical_source_and_export_verification_agrees(tmp_path):
    from cef.alternating import AlternatingEngine
    from test_cef_alternating import config, AlgorithmFake
    from cef.reporting import verify_export
    c = config(tmp_path, 2)
    c.update(manual_rounds=True, max_iterations=None, measured_research_loop_v1=True,
             terminal_selection=dict(count=2, seed=2025))
    original = row('original', 1, 'original')
    c['data_manifest']['train'] = [original]
    def provider(engine, number, parent):
        return dict(training_protocol='cef_tsp_original64_supplement64_v1',
                    train=[original, row('supplement', number + 1)])
    engine = AlternatingEngine(c, AlgorithmFake(), provider)
    assert engine.run()['status'] == 'paused'
    assert not (engine.archive.root / 'terminal_selection').exists()
    assert engine.run(manual_next=True)['status'] == 'paused'
    current = engine.best()
    result = engine.finish_manual()
    assert result['status'] == 'finished'
    assert result['selection']['metric'].endswith('gap_pct_v1')
    assert result['best']['selection_score'] == pytest.approx(0.)
    assert engine.best() == current  # selection must not rewrite the research incumbent
    _, frozen, source = verify_export(c['run_dir'])
    assert frozen['best'] == result['best']
    assert digest(source) == result['best']['source_hash']
    calls = len(engine.archive.of('charge'))
    assert engine.finish_manual() == result
    assert len(engine.archive.of('charge')) == calls


def test_safe_pause_and_resume_preserve_completed_selection_cases(tmp_path):
    from cef.tool_session import TaskPaused
    engine, selector = fixture(tmp_path)
    original = engine.runner.case
    calls = []
    def pause_after_case(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(1)
        if len(calls) == 1:
            (engine.archive.root / 'pause.request').write_text('pause')
        return result
    engine.runner.case = pause_after_case
    with pytest.raises(TaskPaused):
        selector.select()
    (engine.archive.root / 'pause.request').unlink()
    assert selector.select()['winner']['candidate_id'] == 'old'
    assert len(calls) == 6


def test_new_challenge_changes_common_snapshot_not_historical_source_eligibility(tmp_path):
    engine, selector = fixture(tmp_path)
    first = selector.select()
    path = tmp_path / 'epoch3.json'
    path.write_text(canonical(dict(round=3, data_manifest=dict(train=[row('new', 5)]))))
    engine.archive.add('training_epoch', dict(round=3, artifact=receipt(path), evaluation_hash='epoch3'))
    engine.archive.add('round_complete', dict(round=3))
    engine.training_epoch = 3
    second = selector.select()
    assert first['identity'] != second['identity']
    assert second['pool_count'] == 3
    assert len(second['scores']) == 2


def test_private_rsi_development_cannot_enter_terminal_pool(tmp_path):
    engine, selector = fixture(tmp_path)
    engine._private_eval_hashes = {digest(canonical(engine.adapter.solver_input(row('private', 2)['instance'])))}
    with pytest.raises(ValueError, match='private'):
        selector.select()


def test_inner_rsi_episode_does_not_inherit_outer_terminal_selection(tmp_path):
    from cef.rsi import make_task
    from test_cef_rsi import tiny_task
    task = tiny_task(tmp_path)
    c = dict(task['config'], terminal_selection=dict(count=64, seed=2025))
    made = make_task(c, task['parent_source'], dict(protocol='rsi_synthetic_development_v1', instances=task['development']))
    assert not made['config'].get('terminal_selection')


def manual_engine(tmp_path, test_rows=None):
    from cef.alternating import AlternatingEngine
    from test_cef_alternating import config, AlgorithmFake
    c = config(tmp_path, 2)
    c.update(manual_rounds=True, max_iterations=None, measured_research_loop_v1=True,
             terminal_selection=dict(count=2, seed=2025))
    original = row('original', 1, 'original')
    c['data_manifest']['train'] = [original]
    if test_rows is not None:
        c['data_manifest']['test'] = test_rows
        c['test_repeats'] = 1
    def provider(engine, number, parent):
        return dict(training_protocol='cef_tsp_original64_supplement64_v1',
                    train=[original, row('supplement', number + 1)])
    engine = AlternatingEngine(c, AlgorithmFake(), provider)
    return c, engine


def test_export_and_actual_benchmark_use_old_winner_not_latest_research_program(tmp_path):
    import numpy as np
    from scripts.cef_alternating_launcher import finish_search
    path = tmp_path / 'test.npz'
    np.savez(path, distance_matrix=np.ones((3, 3)) - np.eye(3))
    rows = [dict(id='triangle', split='test', **receipt(path), reference=3.)]
    c, engine = manual_engine(tmp_path, test_rows=rows)
    def case(source, adapter, instance, seed, on_started=None, **kwargs):
        if on_started: on_started()
        scale = instance['distance_matrix'][0][1]
        if scale == 1: gap = 0
        elif '# offspring_2' in source: gap = 10 if scale == 2 else 1
        elif '# offspring_1' in source: gap = 0 if scale == 2 else 2
        else: gap = 2
        return dict(valid=True, objective=instance['reference'] * (1 + gap / 100),
                    fitness=gap, started=True, elapsed=.001, wallclock_s=.001)
    engine.runner.case = case
    assert engine.run()['status'] == 'paused'
    first = engine.best()['source_hash']
    assert engine.run(manual_next=True)['status'] == 'paused'
    latest = engine.best()['source_hash']
    assert latest != first
    result = engine.finish_manual()
    assert result['best']['source_hash'] == first
    assert engine.best()['source_hash'] == latest
    c.update(round_benchmark=True, test_repeats=1)
    test = dict(instances=rows, test_repeats=1, evaluation_seeds={'triangle:0':2025})
    with patch('cef.reporting.audit_test'), patch('cef.round_benchmark.monitor_round', side_effect=AssertionError('must test selected source')):
        tested = finish_search(engine, c, test, tmp_path, result)
    assert tested['valid']
    assert tested['mean_gap_pct'] == 0
    assert (tmp_path / 'test/freeze.json').is_file()
    import json
    assert json.loads((tmp_path/'test/freeze.json').read_text())['source_hash'] == first


def test_observation_commit_interruption_preserves_actual_elapsed_accounting(tmp_path):
    c, engine = manual_engine(tmp_path)
    engine.run(); engine.run(manual_next=True)
    def measured(source, adapter, instance, seed, on_started=None, **kwargs):
        if on_started: on_started()
        return dict(valid=True, objective=instance['reference'], fitness=0., started=True, elapsed=.125)
    engine.runner.case = measured
    add = Archive.add
    interrupted = []
    def fault(archive, kind, data):
        if archive.root.name == 'terminal_selection' and kind == 'execution' and not interrupted:
            interrupted.append(True)
            raise OSError('interrupted after shared observation commit')
        return add(archive, kind, data)
    with patch.object(Archive, 'add', fault), pytest.raises(OSError):
        engine.finish_manual()
    result = engine.finish_manual()
    terminal = Archive(engine.archive.root/'terminal_selection')
    owned = {r['key'] for r in terminal.of('execution_start')}
    expected = sum(r['record']['elapsed'] for r in terminal.of('execution') if r['key'] in owned)
    assert expected > 0
    assert any(r['reused'] and r['key'] in owned for r in terminal.of('execution'))
    assert result['resource_usage']['known_terminal_selection_solve_seconds'] == pytest.approx(expected)
    assert result['resource_usage']['terminal_selection_unknown_outcomes'] == 0


def test_read_only_verification_rejects_missing_observation_without_execution(tmp_path):
    from cef.terminal_selection import TerminalSelector
    engine, selector = fixture(tmp_path)
    selector.select()
    selector.measurements.archive.records = [r for r in selector.measurements.archive.records if r['kind'] != 'observation']
    with patch.object(engine.runner, 'case', side_effect=AssertionError('verification cannot execute')):
        with pytest.raises(ValueError, match='observation missing'):
            selector.select(allow_execute=False)


def test_explicit_selection_launcher_needs_no_api_and_does_not_finish_search(tmp_path):
    from scripts.cef_alternating_launcher import run_folder
    c, engine = manual_engine(tmp_path, test_rows=[])
    engine.run(); engine.run(manual_next=True)
    test = dict(instances=[], test_repeats=1, evaluation_seeds={})
    with (patch('scripts.cef_alternating_launcher.Model', side_effect=AssertionError('no model')),
         patch('scripts.cef_alternating_launcher.balance_snapshot', side_effect=AssertionError('no network')),
         patch('scripts.cef_alternating_launcher.matching_receipt', side_effect=AssertionError('no preflight')),
         patch('scripts.cef_alternating_launcher.load_env')):
        result = run_folder(c, test, tmp_path, True, operation='select')
    assert result['winner']['selection_metric'].endswith('gap_pct_v1')
    assert not Archive(engine.archive.root).of('manual_finished')
    assert not (tmp_path/'test').exists()


def test_auto_target_selects_and_finishes_once_then_is_idempotently_resumable(tmp_path):
    from scripts.cef_alternating_launcher import run_until
    archive = Archive(tmp_path/'search')
    archive.add('round_complete', dict(round=1))
    operations = []
    def run(config, test, folder, resume, *, operation):
        operations.append(operation)
        a = Archive(folder/'search')
        if operation == 'next':a.add('round_complete', dict(round=2))
        else:a.add('manual_finished', dict(rounds=2))
    c = dict(manual_rounds=True, terminal_selection=dict(count=64, seed=2025))
    with patch('scripts.cef_alternating_launcher.run_folder', side_effect=run):
        run_until(c, {}, tmp_path, 2)
        assert operations == ['next', 'finish']
        run_until(c, {}, tmp_path, 2)
        assert operations == ['next', 'finish', 'finish']


def test_auto_honors_pause_arriving_at_completed_round_boundary(tmp_path):
    from scripts.cef_alternating_launcher import run_until
    a = Archive(tmp_path/'search')
    a.add('round_complete', dict(round=1))
    operations = []
    def pause_on_completion(config, test, folder, resume, *, operation):
        operations.append(operation)
        Archive(folder/'search').add('round_complete', dict(round=2))
        (folder/'search/pause.request').write_text('user pause')
        return dict(status='paused')
    c = dict(manual_rounds=True, terminal_selection=dict(count=64, seed=2025))
    with patch('scripts.cef_alternating_launcher.run_folder', side_effect=pause_on_completion):
        run_until(c, {}, tmp_path, 2)
    assert operations == ['next']
    assert (tmp_path/'search/pause.request').exists()


def test_conflicting_references_for_same_challenge_are_not_silently_mixed(tmp_path):
    engine, selector = fixture(tmp_path)
    path = tmp_path/'epoch3.json'
    repeated = row('supplement', 2)
    repeated['instance']['reference'] = 99.
    path.write_text(canonical(dict(round=3, data_manifest=dict(train=[repeated]))))
    engine.archive.add('training_epoch', dict(round=3, artifact=receipt(path), evaluation_hash='epoch3'))
    engine.archive.add('round_complete', dict(round=3))
    engine.training_epoch = 3
    with pytest.raises(ValueError, match='conflicting reference'):
        selector.select()


def test_original_group_reuses_exact_shared_training_observation(tmp_path):
    from cef.measurements import SharedMeasurements, observation_key
    from cef.terminal_selection import TerminalSelector
    engine, _ = fixture(tmp_path)
    engine.shared_measurements = SharedMeasurements(tmp_path/'measurements')
    selector = TerminalSelector(engine)
    snapshot = selector.snapshot()
    candidate = snapshot['candidates'][0]
    source = engine.archive.read_source(candidate['source_hash'])
    instance = engine.adapter.load(snapshot['original'][0]['row'])
    contract = snapshot['contract']; seed = snapshot['solver_seed']
    key = observation_key(source, instance, seed, contract)
    identity = dict(source_hash=candidate['source_hash'], instance_hash=digest(canonical(instance)), seed=seed, contract=contract)
    prior = dict(valid=True, objective=instance['reference']*1.01, fitness=1., elapsed=.125, started=True)
    engine.shared_measurements.obtain(key, identity, lambda: prior)
    calls = []
    case = engine.runner.case
    def count(*args, **kwargs):
        calls.append(1)
        return case(*args, **kwargs)
    engine.runner.case = count
    result = selector.select()
    assert len(calls) == 5
    assert result['winner']['selection_score'] == pytest.approx(1.)


def test_fixed_round_automatic_search_performs_terminal_selection(tmp_path):
    from cef.alternating import AlternatingEngine
    from test_cef_alternating import config, AlgorithmFake
    c = config(tmp_path, 2)
    c.update(measured_research_loop_v1=True, terminal_selection=dict(count=2, seed=2025))
    original = row('original', 1, 'original')
    c['data_manifest']['train'] = [original]
    def provider(engine, number, parent):
        return dict(training_protocol='cef_tsp_original64_supplement64_v1',
                    train=[original, row('supplement', number+1)])
    engine = AlternatingEngine(c, AlgorithmFake(), provider)
    result = engine.run()
    assert result['status'] == 'finished'
    assert len(engine.archive.of('round_complete')) == 2
    assert result['selection']['sample_count'] == 2
    assert not engine.archive.of('manual_finished')


def test_changed_saved_selection_result_is_rejected_read_only(tmp_path):
    import json
    engine, selector = fixture(tmp_path)
    result = selector.select()
    path = Path(result['summary'])
    saved = json.loads(path.read_text())
    saved['winner']['source_hash'] = 'tampered'
    path.write_text(canonical(saved))
    with patch.object(engine.runner, 'case', side_effect=AssertionError('no execution')):
        with pytest.raises(ValueError, match='result changed'):
            selector.select(allow_execute=False)


def test_original_and_challenge_groups_keep_equal_weight_with_unequal_counts(tmp_path):
    engine, selector = fixture(tmp_path)
    def case(source, adapter, instance, seed, on_started=None, **kwargs):
        if on_started: on_started()
        original = instance['distance_matrix'][0][1] == 1
        gap = (8 if original else 0) if '# old' in source else (0 if original else 6)
        return dict(valid=True, objective=instance['reference']*(1+gap/100), fitness=gap, elapsed=.001, started=True)
    engine.runner.case = case
    result = selector.select()
    assert result['winner']['candidate_id'] == 'latest'
    assert result['winner']['selection_score'] == pytest.approx(3.)
    assert next(s['score'] for s in result['scores'] if s['candidate_id']=='old') == pytest.approx(4.)
