import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cef.ledger import BudgetLedger
from cef.model import Model
from cef.store import Archive, canonical, digest
from cef.tool_session import ToolSession


def test_borda_scores_illegal_zero_negative_and_relative_ties():
    from cef.stage3_rules import borda_rank

    pool = {
        'a': dict(values={'zero': 0, 'negative': -2, 'tie': 10}),
        'b': dict(values={'zero': None, 'negative': -1, 'tie': 10 + 1e-9}),
        'c': dict(values={'zero': 0, 'negative': -3, 'tie': None}),
    }
    rows = {row['source_id']: row for row in borda_rank(pool)}
    assert [rows[s]['borda'] for s in ('a', 'b', 'c')] == pytest.approx([4 / 6, 1.5 / 6, 3.5 / 6])
    assert borda_rank(pool, direction='maximize')[0]['source_id'] == 'a'


def test_borda_ties_use_legality_then_ast_then_loc():
    from cef.stage3_rules import borda_rank

    pool = {sid: dict(values={'a': 0}, ast_nodes=nodes, source_lines=lines)
            for sid, nodes, lines in [('small_ast', 8, 10), ('few_lines', 9, 2), ('larger', 9, 4)]}
    assert [r['source_id'] for r in borda_rank(pool)] == ['small_ast', 'few_lines', 'larger']
    assert borda_rank({'invalid': dict(values={'a': None})})[0]['borda'] == 0


def test_fixed_stage3_output_length_recovery_and_cache_accounting(tmp_path, monkeypatch):
    from cef.stage3_evolve import Stage3Budget, Stage3Session, stage3_model_config
    from cef.tool_session import LENGTH_RECOVERY_PROMPT

    monkeypatch.setenv('TEST_STAGE3_KEY', 'fixture')
    provider = Archive(tmp_path / 'provider')
    config = dict(stage3_model_config(), endpoint='https://example.invalid', api_key_env='TEST_STAGE3_KEY', route='direct',
                  wire_api='chat_completions', provider='fixture', model_snapshot='fixture',
                  model_sampling={}, request_timeout_s=1, max_output_tokens=65536, model_context_limit=5000)
    model = Model(config, provider, BudgetLedger(provider, {}, enforce_limits=False))
    sent = []

    async def receive(request, timeout, state):
        sent.append(request)
        state['usage'] = dict(prompt_tokens=100, completion_tokens=6,
                              prompt_tokens_details=dict(cached_tokens=95),
                              completion_tokens_details=dict(reasoning_tokens=4))
        if len(sent) < 4:
            state.update(finish='length', message=dict(role='assistant', content=None,
                         reasoning_content='PARTIAL REASONING'))
        else:
            state.update(finish='tool_calls', message=dict(role='assistant', content=None, tool_calls=[
                dict(type='function', id='done', function=dict(name='finalize', arguments='{}'))]))

    monkeypatch.setattr(model, '_receive_native', receive)
    budget = Stage3Budget(Archive(tmp_path / 'budget'), total=60)
    session = Stage3Session(tmp_path / 'round', model, [
        dict(type='function', function=dict(name='finalize', parameters=dict(type='object', properties={})))
    ], lambda *_: dict(task_completion=dict(accepted=True, value='success')),
        role='thesis', system='test', payload={}, completion_tools=['finalize'],
        budget=budget, token_limit=60, retry_truncated=True, length_retry_limit=3)
    assert session.run() == 'success'
    assert all(row['max_tokens'] == 65536 for row in sent)
    assert [row['data']['finish_reason'] for row in provider.records if row['kind'] == 'provider_response'] == [
        'length', 'length', 'length', 'tool_calls']
    assert all(msg['role'] != 'assistant' for req in sent for msg in req['messages'])
    assert all([m['role'] for m in req['messages']] == ['system', 'user'] for req in sent)
    assert all(req['messages'][-1]['content'] == sent[0]['messages'][-1]['content'] + '\n\n'
               + LENGTH_RECOVERY_PROMPT for req in sent[1:])
    summary = budget.summary()
    assert (summary['raw_prompt_tokens'], summary['cached_tokens'], summary['output_tokens'],
            summary['charged_tokens'], summary['reasoning_tokens']) == (400, 380, 24, 44, 16)


def test_native_output_limit_reserves_context_room():
    from cef.model import complete_native_action, native_output_limit

    cap, input_estimate = native_output_limit(dict(max_output_tokens=65536, model_context_limit=4200),
                                              [dict(role='user', content='context' * 150)], [])
    assert cap == 4200 - input_estimate - 2048
    call = dict(type='function', id='call', function=dict(name='finalize_round', arguments='{}'))
    assert complete_native_action(dict(tool_calls=[call]))
    assert not complete_native_action(dict(tool_calls=[call, call]))
    call['function']['arguments'] = '{"description":'
    assert not complete_native_action(dict(tool_calls=[call]))


def test_tool_observation_fold_preserves_raw_receipt(tmp_path):
    from cef.tool_session import truncate_middle

    original = 'A' * 5000 + 'M' * 1000 + 'Z' * 5000
    folded = truncate_middle(original)
    assert folded.startswith('A' * 5000) and folded.endswith('Z' * 5000)
    assert '1000' in folded
    session = ToolSession(tmp_path, SimpleNamespace(config={}), [], None, role='editor',
                          system='test', payload={}, tool_output_max_chars=10000)
    assert json.loads(session._tool_content(dict(source=original)))['preview'] == truncate_middle(
        canonical(dict(source=original)))


def test_borda_disallows_double_invalid_tie_and_uses_absolute_tolerance():
    from cef.stage3_rules import borda_profiles

    pool = {sid: dict(values={'tie': value, 'illegal': None}) for sid, value in [('a', 0), ('b', 1e-10)]}
    assert borda_profiles(pool) == {'a': {'tie': .5, 'illegal': 0.0}, 'b': {'tie': .5, 'illegal': 0.0}}


def test_blueprint_budget_counts_chinese_and_english():
    from cef.stage3_rules import validate_blueprint

    exact = '队' * 98 + ' indexed queue'
    assert validate_blueprint(exact) == exact
    assert validate_blueprint(' 队' + exact) == '队' * 99 + ' indexed'
    assert validate_blueprint('word ' * 101) == ' '.join(['word'] * 100)
    for text in ('', ' ' * 100):
        with pytest.raises(ValueError, match='nonempty'):
            validate_blueprint(text)
    with pytest.raises(ValueError, match='host-only'):
        validate_blueprint('word ' * 100 + '[IMPROVED]')


def test_legacy_student_t_without_scipy(monkeypatch):
    from cef import fce_whitebox_race as race

    monkeypatch.setattr(race, 'scipy_t', None)
    race.student_critical.cache_clear()
    for df, expected in [(1, 12.706204736), (15, 2.131449546), (31, 2.039513446)]:
        assert race.student_critical(df) == pytest.approx(expected, rel=2e-9)
    race.student_critical.cache_clear()


def test_host_validation_stamps_use_the_direct_parent_and_shared_reference():
    from cef.stage3_rules import borda_rank, grade_submission

    pool = {'top': dict(values={'a': 1, 'b': 0, 'c': 100}),
            'parent': dict(values={'a': 1, 'b': 1, 'c': 100})}
    for name, objectives, admitted in (
            ('top', {'a': 0, 'b': 0, 'c': 100}, True),
            ('specialist', {'a': 5, 'b': 5, 'c': 0}, False),
            ('loss', {'a': 3, 'b': 3, 'c': 101}, False)):
        ranking = borda_rank(dict(pool, **{name: dict(values=objectives)}), scorer='relative_best')
        receipt = grade_submission(ranking, name, 'parent', scorer='relative_best', direction='minimize', case_count=3)
        assert receipt['admitted'] is admitted
        assert receipt['validation'].startswith('[IMPROVED' if admitted else '[REGRESSED')


def test_cold_twelve_tool_limit_even_in_one_response_and_host_completes(tmp_path, monkeypatch):
    from cef.stage3_evolve import DryRunModel, main

    def reply(self, messages, tools, role):
        assert role == 'initialization' and [m['role'] for m in messages] == ['system', 'user']
        actions = [('register_solver', dict(source=self.source))]
        actions.extend(('read_source', dict(source_id=digest(self.source))) for _ in range(12))
        return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=10, completion_tokens=1),
                    message=dict(role='assistant', content=None, tool_calls=[
                        dict(id=f'call-{i}', type='function', function=dict(name=name, arguments=canonical(args)))
                        for i, (name, args) in enumerate(actions)]))

    monkeypatch.setattr(DryRunModel, 'exchange', reply)
    result = main(['--dry-run', '--max-case-evals', '192', '--run-dir', str(tmp_path / 'run')])
    assert len(result['initializations']) == 3 and not result['rounds']
    assert result['budget']['case_evals'] == 192 and len(result['convergence']) == 3
    for i in range(1, 4):
        root = tmp_path / 'run' / 'initial' / f'{i:02}'
        session = Archive(root / 'session', read_only=True)
        assert len(session.of('tool_started')) == 12
        assert session.of('tool_completed')[-1]['result']['not_executed']
        assert Archive(root / 'research', read_only=True).of('stage3_vault')[0]['blueprint_origin'] == 'host_ast'


def test_failed_cold_slot_restarts_with_saved_settings_and_distinct_billing(tmp_path, monkeypatch):
    from cef.stage3_evolve import DryRunModel, main

    def fail(self, messages, tools, role):
        return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=7, completion_tokens=4),
                    message=dict(role='assistant', content=None, tool_calls=[
                        dict(id='bad-cold', type='function', function=dict(name='report_blocker',
                            arguments=canonical(dict(reason='fixture static-check dead end'))))]))

    root = tmp_path / 's3v2_preflight_s2025'
    original = DryRunModel.exchange
    monkeypatch.setattr(DryRunModel, 'exchange', fail)
    stopped = main(['--dry-run', '--mode', 'blackbox', '--workers', '3', '--rounds', '1',
                    '--max-case-evals', '256', '--run-dir', str(root)])
    assert stopped['source_id'] is None
    old = (root / 'initial/01/session/facts.jsonl').read_bytes()
    monkeypatch.setattr(DryRunModel, 'exchange', original)
    resumed = main(['--run-dir', str(root)])
    assert resumed['dry_run'] and resumed['mode'] == 'blackbox' and len(resumed['rounds']) == 1
    assert resumed['budget']['case_evals'] == 256
    assert resumed['budget']['charged_tokens'] == stopped['budget']['charged_tokens'] + 120
    assert resumed['budget']['requests'] == stopped['budget']['requests'] + 12
    assert old in [p.read_bytes() for p in root.glob('initial/01_failed_attempt*/session/facts.jsonl')]


def test_one_valid_cold_solver_can_continue(tmp_path, monkeypatch):
    from cef.stage3_evolve import DryRunModel, main

    original = DryRunModel.exchange
    def reply(self, messages, tools, role):
        if role != 'initialization' or 'layout 1.' in self.blueprint:
            return original(self, messages, tools, role)
        return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=8, completion_tokens=3),
                    message=dict(role='assistant', content=None, tool_calls=[
                        dict(id='finished-empty', type='function',
                             function=dict(name='report_blocker', arguments=canonical(dict(reason='fixture no draft'))))]))

    monkeypatch.setattr(DryRunModel, 'exchange', reply)
    result = main(['--dry-run', '--rounds', '1', '--max-case-evals', '256',
                   '--run-dir', str(tmp_path / 'run')])
    assert sum(row['source_id'] is not None for row in result['initializations']) == 1
    assert result['initialization_warnings'] and len(result['rounds']) == 1 and result['source_id']


def test_cold_caps_two_pilots_and_only_completes_on_legal_full_board(tmp_path, monkeypatch):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_tools import Stage3Tools

    archive = Archive(tmp_path / 'training')
    cases = {str(i): dict(seed=2025) for i in range(8)}
    materials = SimpleNamespace(cases=cases, instance=lambda cid: cid, adapter=None)
    ledger = Stage3Ledger(tmp_path, dict(seconds=60, seed=2025, workers=1), materials, archive, 24)
    journal = Archive(tmp_path / 'research')
    tools = Stage3Tools(archive, journal, ledger, {}, mode='exec_aware', cold=True, independent=True)
    first, second, excess = [
        tools.register_solver(f'def solve(instance, time_limit_s, seed):\n    return {{"solution": [{i}]}}\n')['source_id']
        for i in range(3)]

    def case(source, adapter, instance, seed, **kwargs):
        valid = digest(source) != first or instance != '3'
        return dict(valid=valid, objective=0 if valid else None, seed=seed, error=None if valid else 'invalid route')

    monkeypatch.setattr(ledger.runner, 'case', case)
    rejected = tools.evaluate_on_dev(first, 'Sequence construction.')
    assert not rejected['valid'] and 'task_completion' not in rejected and not tools.vault()
    assert tools.pilot_check(second)['valid']
    assert tools.pilot_check(second)['valid'] and ledger.case_evals == 10
    with pytest.raises(ValueError, match='pilot budget exhausted'):
        tools.evaluate_on_dev(excess, 'Another construction.')
    assert tools.evaluate_on_dev(second, 'Independent construction.')['task_completion']['accepted']
    assert journal.of('stage3_pilot_started') == [first, second] and ledger.case_evals == 16


def test_improvement_can_enter_even_when_it_is_not_best_against_the_pool():
    from cef.stage3_rules import borda_rank, grade_submission

    pool = {
        'top': dict(values={'a': 1, 'b': 1, 'c': 1}),
        'parent': dict(values={'a': 2, 'b': 2, 'c': 2}),
        'draft': dict(values={'a': 1, 'b': 2, 'c': 2}),
    }
    ranking = borda_rank(pool, scorer='relative_best')
    receipt = grade_submission(ranking, 'draft', 'parent', scorer='relative_best', direction='minimize', case_count=3)
    assert receipt['admitted'] and receipt['delta'] > 0 and ranking[0]['source_id'] == 'top'


@pytest.mark.parametrize('flags, has_whitebox, has_blueprint, scorer', [
    (['--disable-whitebox'], False, True, 'relative_best'),
    (['--disable-blueprint-comp'], True, False, 'relative_best'),
    (['--disable-archive-summary'], True, False, 'relative_best'),
    (['--scorer', 'raw_mean'], True, True, 'raw_mean'),
])
def test_single_ablation_switches(tmp_path, flags, has_whitebox, has_blueprint, scorer):
    from cef.stage3_evolve import main

    root = tmp_path / 'run'
    result = main(['--dry-run', '--rounds', '1', '--max-case-evals', '256',
                   '--run-dir', str(root), *flags])
    record = Archive(root / 'rounds/01/session', read_only=True).of('identity')[0]
    assert ('whitebox_run' in {t['function']['name'] for t in record['tools']}) == has_whitebox
    parent = record['payload']['parent']
    assert parent['source'] == Archive(root / 'training', read_only=True).read_source(parent['source_id'])
    assert 'complement' not in record['payload']
    assert ('archive_summary' in record['payload']) == has_blueprint
    assert ('attempt_history' in record['payload']) == has_blueprint
    assert scorer in parent and result['scorer'] == scorer
    assert sum(result['rounds'][0]['tried_as_primary_count'].values()) == 1
    assert result['convergence'][-1]['best_dev_score'] == result['ranking'][0][scorer]


def test_sandbox_watchdog_meters_cpu():
    from cef.fce_whitebox_sandbox import run_script

    receipt = {}
    result = run_script('while True: pass', .4, lambda *_: None, cpu_receipt=receipt)
    assert 'timeout' in result['error']
    assert receipt['process_cpu_s'] > 0


@pytest.mark.parametrize('timed_out', [False, True], ids=['early-exit', 'watchdog-kill'])
def test_sandbox_unread_large_input_preserves_diagnostic(monkeypatch, timed_out):
    import sys
    from cef import fce_whitebox_sandbox as sandbox

    payload = b'x' * (2 * 1024 * 1024 + 1)
    child = '''from pathlib import Path
import time
print('{"op":"cases","args":[]}', flush=True)
deadline = time.monotonic() + 8
while not Path('exit-now').exists() and time.monotonic() < deadline:
    time.sleep(.01)
raise SystemExit(7)
'''
    launch = sandbox.diagnostic_process
    scratch = None

    def launch_nonreader(_command, **kwargs):
        nonlocal scratch
        scratch = Path(kwargs['cwd'])
        # Keep a pending buffered reply when the real pipe breaks during flush.
        return launch([sys.executable, '-I', '-B', '-c', child], bufsize=len(payload) + 64, **kwargs)

    monkeypatch.setattr(sandbox, 'diagnostic_process', launch_nonreader)
    requests = []

    def dispatch(op, args, remaining):
        requests.append(op)
        if not timed_out:
            (scratch / 'exit-now').touch()
        return payload

    receipt = {}
    result = sandbox.run_script('pass', 2.0 if timed_out else 5.0, dispatch, cpu_receipt=receipt, stage3={})
    assert requests == ['cases']
    expected = 'diagnostic timeout' if timed_out else 'diagnostic process exited without a result'
    assert result == dict(pages=[], truncated=False, error=expected)
    assert receipt['started'] and receipt['process_cpu_s'] >= 0


def test_pilot_then_dev_does_not_rerun_16_cases(tmp_path, monkeypatch):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_tools import Stage3Tools

    board = {str(i): dict(seed=2025) for i in range(64)}
    sources = Archive(tmp_path / 'training')
    materials = SimpleNamespace(cases=board, instance=lambda cid: cid, adapter=None)
    ledger = Stage3Ledger(tmp_path, dict(seconds=60, seed=2025, workers=2), materials, sources, 64)
    calls = []

    def case(source, adapter, instance, seed, **kwargs):
        calls.append(instance)
        return dict(valid=True, objective=0, seed=seed, progress=dict(first_feasible=dict(objective=0),
                    best_observed=dict(objective=0), checkpoints=[]))

    monkeypatch.setattr(ledger.runner, 'case', case)
    tools = Stage3Tools(sources, Archive(tmp_path / 'research'), ledger, {}, mode='exec_aware')
    sid = tools.register_solver('def solve(instance, time_limit_s, seed):\n    return {"solution": [0]}\n')['source_id']
    result = tools.pilot_check(sid)
    assert result['valid'] and sorted(calls, key=int) == list(board)[::4]
    result = tools.evaluate_on_dev(sid, 'Data structure: list. Search mechanism: enumeration.')
    assert result['status'] == 'submitted'
    assert result['task_completion']['accepted']
    assert sorted(calls, key=int) == list(board)
    assert len(ledger.archive.of('case_launched')) == 64
    assert tools.evaluate_on_dev(sid, 'Data structure: list. Search mechanism: enumeration.') == result
    assert len(calls) == 64


@pytest.fixture
def pilot_tools(tmp_path, monkeypatch):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_tools import Stage3Tools

    board = {str(i): dict(seed=2025) for i in range(64)}
    sources = Archive(tmp_path / 'training')
    materials = SimpleNamespace(cases=board, instance=lambda cid: cid, adapter=None)
    ledger = Stage3Ledger(tmp_path, dict(seconds=60, seed=2025, workers=1), materials, sources, 128)
    parent_source = 'def solve(instance, time_limit_s, seed):\n    return {"solution": [0]}\n'
    parent = sources.source(parent_source)
    objectives, calls = {parent_source: 1.0}, []

    def case(source, adapter, instance, seed, **kwargs):
        calls.append(instance)
        value = objectives[source]
        return dict(valid=value is not None, objective=value, seed=seed,
                    error='invalid test candidate' if value is None else None)

    monkeypatch.setattr(ledger.runner, 'case', case)
    ledger.evaluate([parent], board)
    calls.clear()
    pool = {parent: dict(source_id=parent, values=dict.fromkeys(board, 1.0))}
    tools = Stage3Tools(sources, Archive(tmp_path / 'research'), ledger, pool, mode='exec_aware', parent=parent)
    return tools, parent_source, objectives, calls


@pytest.mark.parametrize('objective,status', [(None, 'pilot_failed'), (1.0, 'pilot_not_improving'),
                                             (2.0, 'pilot_not_improving'), (0.5, 'submitted')])
def test_stage3_model_submission_checks_pilot_before_full_board(pilot_tools, objective, status):
    tools, parent_source, objectives, calls = pilot_tools
    candidate = parent_source + '_FINAL_TAG = 1\n'
    objectives[candidate] = objective
    sid = tools.register_solver(candidate)['source_id']
    blueprint = 'Data structure: list. Search mechanism: fixed traversal.'
    if objective == 1.0:
        pilot = tools.pilot_check(sid)
        assert pilot['ties'] == 16
        tools.ledger.max_case_evals = tools.ledger.case_evals
    result = tools.evaluate_on_dev(sid, blueprint)
    assert result['source_id'] == sid and result['status'] == status
    if status == 'submitted':
        assert result['task_completion']['accepted'] and tools.vault()[0]['source_id'] == sid
        assert calls == tools.pilot + [case for case in tools.board if case not in tools.pilot]
        assert tools.ledger.case_evals == 128
    else:
        assert 'task_completion' not in result and not tools.vault()
        assert result['valid'] is (objective is not None)
        assert calls == (tools.pilot[:1] if objective is None else tools.pilot)
        assert tools.ledger.case_evals == 64 + len(calls)
        assert tools.evaluate_on_dev(sid, blueprint) == result
        assert tools.ledger.case_evals == 64 + len(calls)


def test_stage3_pilot_reads_parent_receipts_for_free(pilot_tools):
    tools, _, _, calls = pilot_tools

    receipt = tools.pilot_check(tools.parent)
    assert receipt['cached_pool_member'] is True
    assert receipt['valid'] and receipt['ties'] == receipt['legal_cases'] == 16
    assert receipt['wins'] == receipt['losses'] == 0
    assert [row['case_id'] for row in receipt['cases']] == tools.pilot
    assert all(row['objective'] == row['parent_objective'] == 1.0 for row in receipt['cases'])
    assert 'leaf_hotspots' in receipt
    assert tools.pilot_check(tools.parent) == receipt
    assert tools.ledger.case_evals == 64 and not calls
    assert not tools.journal.of('stage3_pilot')


def test_stage3_patch_accepts_extra_explanation_fields(pilot_tools):
    tools, source, _, _ = pilot_tools
    schema = next(tool['function'] for tool in tools.schemas if tool['function']['name'] == 'patch_solver')
    edit = schema['parameters']['properties']['edits']['items']
    assert edit.get('additionalProperties', True)
    result = tools.patch_solver(tools.parent, [{'old': '[0]', 'new': '[1]', 'comment': 'change start'}],
                                'Change the traversal start.')
    assert tools.read_source(result['source_id'])['source'] == source.replace('[0]', '[1]')
    with pytest.raises(ValueError, match='replacements'):
        tools.patch_solver(tools.parent, [{'old': '[0]', 'new': 1, 'comment': 'malformed'}], 'Invalid patch.')


def test_real_pilot_rejects_worse_return_and_keeps_hotspots(tmp_path):
    from cef.fce_measurements import Stage3Ledger
    from cef.stable_selection import ObjectiveAdapter
    from cef.stage3_tools import Stage3Tools
    from cef.tasks import TaskAdapter

    source = """import time
def solve(instance, time_limit_s, seed, *, observer=None):
    observer([0, 2, 1, 3])
    until = time.monotonic() + 0.12
    while time.monotonic() < until:
        pass
    return {"solution": [0, 1, 2, 3]}
"""
    archive = Archive(tmp_path / 'training')
    adapter = TaskAdapter('tsp')
    materials = SimpleNamespace(cases={str(i): dict(seed=2025) for i in range(8)},
                                adapter=ObjectiveAdapter(adapter),
                                instance=lambda _: adapter.stage3_instance(4, 2025, dry_run=True))
    ledger = Stage3Ledger(tmp_path, dict(seconds=1, seed=2025, workers=1), materials, archive, 8)
    tools = Stage3Tools(archive, Archive(tmp_path / 'research'), ledger, {}, mode='exec_aware')
    error = tools.call('register_solver', dict(source='def solve('))['error']
    assert error['type'] == 'SyntaxError' and error['line'] == 1
    sid = tools.register_solver(source)['source_id']
    report = tools.pilot_check(sid)
    assert report['valid'] is False
    assert report['failure']['violation'] == 'returned solution worse than verified incumbent'
    assert report['failure']['first_objective'] == 19
    assert report['failure']['objective'] == 25
    assert report['leaf_hotspots']
    assert ledger.case_evals == 1
    assert ledger.cpu_summary()['development_cpu_s'] > 0
    assert tools.whitebox_run('print(sum(range(10000)))')['error'] is None
    cpu = ledger.cpu_summary()
    assert cpu['sandbox_cpu_s'] > 0
    assert cpu['total_solver_cpu_s'] == pytest.approx(cpu['development_cpu_s'] + cpu['sandbox_cpu_s'])
    submission = tools.evaluate_on_dev(sid, 'Data structure: list. Search mechanism: fixed order.')
    assert submission['task_completion']['accepted'] and not submission['valid']
    assert submission['failures'][0]['violation'] == 'returned solution worse than verified incumbent'
    assert ledger.case_evals == 8


def test_old_run_cannot_be_rebound_or_repaired(tmp_path):
    from cef.stage3_evolve import main

    training = Archive(tmp_path / 'training')
    training.add('round', dict(number=1))
    path = training.path
    path.write_bytes(path.read_bytes() + b'{"partial":')
    digest_before = path.read_bytes()
    with pytest.raises(ValueError, match='own checkpoints'):
        main(['--dry-run', '--run-dir', str(tmp_path)])
    assert path.read_bytes() == digest_before
    assert not (tmp_path / 'owner.lock').exists()


def test_training_resume_reuses_paid_pilot_and_completed_dev_cases(tmp_path, monkeypatch):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_tools import Stage3Tools

    archive = Archive(tmp_path / 'training')
    materials = SimpleNamespace(cases={str(i): dict(seed=2025) for i in range(8)},
                                adapter=None, instance=lambda case: case)
    profile = dict(seconds=60, workers=1, seed=2025)
    ledger = Stage3Ledger(tmp_path, profile, materials, archive, 8)
    calls = []

    def solve(source, adapter, instance, seed, **kwargs):
        calls.append(instance)
        if calls.count('2') == 1 and instance == '2':
            raise InterruptedError('process stopped mid-board')
        return dict(valid=True, objective=0, seed=seed)

    monkeypatch.setattr(ledger.runner, 'case', solve)
    journal = Archive(tmp_path / 'research')
    tools = Stage3Tools(archive, journal, ledger, {}, mode='blackbox')
    sid = tools.register_solver('def solve(instance, time_limit_s, seed):\n    return {"solution": []}\n')['source_id']
    blueprint = 'Data structure: list. Search mechanism: enumeration.'
    assert tools.pilot_check(sid)['valid']
    with pytest.raises(InterruptedError):
        tools.evaluate_on_dev(sid, blueprint)
    assert calls == ['0', '4', '1', '2']
    resumed = Stage3Ledger(tmp_path, profile, materials, archive, 8)
    monkeypatch.setattr(resumed.runner, 'case', solve)
    tools = Stage3Tools(archive, Archive(tmp_path / 'research'), resumed, {}, mode='blackbox')
    assert tools.evaluate_on_dev(sid, blueprint)['valid']
    assert calls == ['0', '4', '1', '2', '2', '3', '5', '6', '7']
    assert resumed.case_evals == 8
    assert len(resumed.archive.of('case_launched')) == 9
    assert sum(row['reused_budget_slot'] for row in resumed.archive.of('case_launched')) == 1


def test_sandbox_dev_cases_lazy_copies_and_evaluator():
    from cef.fce_whitebox_sandbox import run_script

    requested = []

    def dispatch(op, args, _remaining):
        requested.append((op, args))
        if op == 'case_ids':
            return ['a', 'b']
        if op == 'case':
            return dict(weights=[1, 2])
        if op == 'evaluate':
            assert args == ['b', [1]]
            return dict(valid=True, objective=2, violation=None)
        pytest.fail(op)

    result = run_script('from copy import deepcopy\n'
                        'assert len(DEV_CASES) == 2\n'
                        'x = deepcopy(DEV_CASES[1]["instance"])\n'
                        'assert x["weights"] == [1, 2]\n'
                        'print(evaluate_case(x, [1])["objective"])', 3, dispatch, allow_dev=True)
    assert result['error'] is None
    assert result['pages'] == ['2\n']
    assert requested == [('case_ids', []), ('case', ['b']), ('evaluate', ['b', [1]])]


def test_stage3_whitebox_loads_solver_module_and_limits_micro_experiments(tmp_path):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_tools import Stage3Tools

    sources = Archive(tmp_path / 'training')
    adapter = SimpleNamespace(solver_input=lambda case: case)
    materials = SimpleNamespace(cases={'dev': dict(seed=2025)}, adapter=adapter, instance=lambda _: {'size': 4})
    ledger = Stage3Ledger(tmp_path, dict(seconds=60, seed=2025, workers=2), materials, sources, 64)
    tools = Stage3Tools(sources, Archive(tmp_path / 'research'), ledger, {}, mode='exec_aware')
    source = ('from functools import partial\ndef helper(x):\n    return x + 1\n'
              'def solve(instance, time_limit_s, seed):\n    return {"solution": [helper(instance["size"])]}\n')
    sid = tools.register_solver(source)['source_id']
    names = 'math, random, time, collections, heapq, itertools, bisect, statistics, functools, copy, array'
    script = (f'import {names}\nfrom array import array as vector\n'
              f'm = load_solver_module("{sid}")\nx = DEV_CASES[0]["instance"]\n'
              f'assert "def helper" in load_solver("{sid}")\n'
              'assert m.helper(3) == 4 and list(vector("i", [2])) == [2]\n'
              'print(m.solve(x, time_limit_s=2, seed=2025)["solution"])\n')
    assert tools.whitebox_run(script)['pages'] == ['[5]\n']
    assert '3' in tools.whitebox_run(script + 'm.solve(x, 60, 2025)')['error']
    assert '3' in tools.whitebox_run(script + f'profile_run("{sid}", x, 4)')['error']
    assert 'outside this diagnostic session' in tools.whitebox_run('load_solver_module("unbound")')['error']
    with pytest.raises(ValueError, match='10'):
        tools.whitebox_run('print(1)', timeout_s=11)
    assert ledger.case_evals == 0


def test_stage3_numpy_solutions_cross_the_whitebox_and_worker_pipes(tmp_path):
    import sys
    from cef.fce_measurements import Stage3Ledger
    from cef.stable_selection import ObjectiveAdapter
    from cef.stage3_tools import Stage3Tools
    from cef.tasks import TaskAdapter

    task = TaskAdapter('tsp')
    instance = task.stage3_instance(4, 2025, dry_run=True)
    sources = Archive(tmp_path / 'training')
    materials = SimpleNamespace(cases={'dev': dict(seed=2025)}, instance=lambda _: instance,
                                adapter=ObjectiveAdapter(task))
    ledger = Stage3Ledger(tmp_path, dict(seconds=2.0, seed=2025, workers=1), materials, sources, 1)
    tools = Stage3Tools(sources, Archive(tmp_path / 'research'), ledger, {}, mode='exec_aware')
    source = '''import numpy as np
from numpy import int64

def solve(instance, time_limit_s, seed, *, observer=None):
    distances = np.asarray(instance['distance_matrix'], dtype=np.float64)
    solution = np.arange(distances.shape[0], dtype=int64)
    solution[1:3] = [2, 1]
    if observer is not None:
        observer(solution)
    return {"solution": solution}
'''
    sid = tools.register_solver(source)['source_id']
    script = f'''import numpy as np
from numpy import int64
case = DEV_CASES[0]["instance"]
arr = load_solver_module("{sid}").solve(case, 1.0, 2025)["solution"]
assert isinstance(arr, np.ndarray) and isinstance(arr[0], int64)
assert evaluate_case(case, arr)["objective"] == 19.0
assert evaluate_case(case, list(arr))["objective"] == 19.0
assert not evaluate_case(case, [np.bool_(False), *list(arr[1:])])["valid"]
assert not evaluate_case(case, arr.astype(np.float64))["valid"]
print("numpy routes verified")
'''
    receipt = tools.whitebox_run(script)
    assert receipt['error'] is None and receipt['pages'] == ['numpy routes verified\n']
    assert ledger.case_evals == 0
    assert ledger.runner.memory_mb == (2048 if sys.platform.startswith('linux') else 1024)
    assert tools.pilot_check(sid)['valid']
    verdict = ledger.get(sid, 'dev')
    assert verdict['valid'] and verdict['objective'] == 19.0
    assert verdict['progress']['best_observed']['objective'] == 19.0


@pytest.mark.parametrize('name', ['tsp', 'fssp', 'cvrp'])
def test_stage3_objective_accepts_integer_numpy_routes_only(name):
    import numpy as np
    from cef.tasks import TaskAdapter

    task = TaskAdapter(name)
    instance = task.stage3_instance(4, 2025, dry_run=True)
    if name == 'cvrp':
        route = np.array([1, 2, 3], dtype=np.int64)
        array = np.empty(1, dtype=object)
        array[0] = route
        assert task.objective(instance, array) == task.objective(instance, [[1, 2, 3]])
        assert task.objective(instance, [route]) == task.objective(instance, [list(route)])
        invalid = [[[np.bool_(True), 2, 3]], [route.astype(float)], [route.reshape(1, 3)]]
    else:
        route = np.arange(4, dtype=np.int64)
        assert task.objective(instance, route) == task.objective(instance, list(range(4)))
        invalid = [[np.bool_(False), 1, 2, 3], route.astype(float), route.reshape(1, 4)]
    for solution in invalid:
        with pytest.raises(ValueError):
            task.objective(instance, solution)


def test_paid_last_evaluation_is_dispatched_with_visible_budget(tmp_path):
    from cef.stage3_evolve import Stage3Budget, Stage3Session

    dispatches = []

    class PaidModel:
        def exchange(self, messages, tools, role):
            return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=7, completion_tokens=5),
                        message=dict(role='assistant', content='', tool_calls=[
                            dict(id=f'paid-{name}', type='function', function=dict(name=name, arguments='{}'))
                            for name in ('register_solver', 'evaluate_on_dev')]))

    def dispatch(name, args):
        dispatches.append(name)
        return dict(task_completion=dict(accepted=True, value='saved'))

    budget = Stage3Budget(Archive(tmp_path / 'budget'), total=10)
    session = Stage3Session(tmp_path / 'turn', PaidModel(),
                            [dict(function=dict(name=n)) for n in ('register_solver', 'evaluate_on_dev')],
                            dispatch, role='thesis', system='test', payload={}, budget=budget, token_limit=0,
                            ledger=SimpleNamespace(remaining=48), max_turns=6,
                            completion_tools=['evaluate_on_dev'], runtime_v2=True, tool_output_max_chars=10000)
    assert session.run() == 'saved'
    assert dispatches == ['evaluate_on_dev']
    blocked, evaluated = session.archive.of('tool_completed')
    assert 'budget' in blocked['result']['error']['message']
    for record in (blocked, evaluated):
        assert record['result']['budget_status'] == dict(turns_remaining=5, case_evals_remaining=48,
                                                        tokens_remaining=0)
        assert 'evaluate_on_dev' in record['result']['budget_reminder']
    assert budget.summary()['charged_tokens'] == 12
    long_result = dict(evaluated['result'], text='x' * 20000)
    assert json.loads(session._tool_content(long_result))['budget_status'] == evaluated['result']['budget_status']


@pytest.mark.parametrize('objective, budget_limit, promoted', [(0.9, 64, True), (1.0, 64, False), (2.0, 64, False), (0.9, 63, False)])
def test_host_completes_only_affordable_strictly_better_pilot(tmp_path, monkeypatch, objective, budget_limit, promoted):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_tools import Stage3Tools

    sources = Archive(tmp_path / 'training')
    materials = SimpleNamespace(cases={str(i): dict(seed=2025) for i in range(64)},
                                adapter=None, instance=lambda case: case)
    ledger = Stage3Ledger(tmp_path, dict(seconds=60, seed=2025, workers=2), materials, sources, budget_limit)
    parent = sources.source('def solve(instance, time_limit_s, seed):\n    return [0]\n')
    pool = {parent: dict(source_id=parent, values=dict.fromkeys(materials.cases, 1.0))}
    monkeypatch.setattr(ledger.runner, 'case', lambda *args, **kwargs: dict(valid=True, objective=objective, seed=2025))
    tools = Stage3Tools(sources, Archive(tmp_path / 'research'), ledger, pool, mode='exec_aware', parent=parent)
    blueprint = 'Data structure: list. Search mechanism: fixed traversal.'
    sid = tools.call('register_solver', dict(source='def solve(instance, time_limit_s, seed):\n    return [1]\n',
                                            design_blueprint=blueprint))['source_id']
    assert tools.pilot_check(sid)['valid'] and ledger.case_evals == 16
    assert tools.complete_passed_pilot() == (sid if promoted else None)
    assert ledger.case_evals == (64 if promoted else 16)
    if promoted:
        assert tools.vault()[0]['design_blueprint'] == blueprint
        assert tools.complete_passed_pilot() is None


def test_stage3_explicit_seed_skips_zero_initialization_and_resumes(tmp_path):
    from cef.stage3_evolve import ROOT, main

    source = tmp_path / 'start.py'
    source.write_bytes((ROOT / 'cef' / 'seeds' / 'tsp.py').read_bytes())
    run = tmp_path / 'run'
    first = main(['--dry-run', '--rounds', '1', '--max-case-evals', '128', '--run-dir', str(run),
                  '--seed-source', str(source)])
    assert first['status'] == 'locked' and first['budget']['case_evals'] == 128
    training = Archive(run / 'training', read_only=True)
    assert not training.of('stage3_initial') and len(training.of('stage3_legacy_initial')) == 1
    assert training.of('stage3_identity')[0]['per_round_tokens'] == 0
    source.unlink()
    assert main(['--run-dir', str(run)]) == first


def test_stage3_resumes_a_model_turn_interrupted_before_dispatch(tmp_path):
    from cef.stage3_evolve import Stage3Budget, Stage3Session

    class ModelBeforeDispatch:
        archive = Archive(tmp_path / 'provider')

        def exchange(self, messages, tools, role):
            return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=1, completion_tokens=1),
                        message=dict(role='assistant', content='', tool_calls=[
                            dict(id='resume', type='function', function=dict(name='evaluate_on_dev', arguments='{}'))]))

    budget = Stage3Budget(Archive(tmp_path / 'budget'), total=10)
    session = Stage3Session(tmp_path / 'turn', ModelBeforeDispatch(),
                            [dict(function=dict(name='evaluate_on_dev'))],
                            lambda *_: dict(task_completion=dict(accepted=True, value='resumed')),
                            role='thesis', system='test', payload={}, budget=budget, token_limit=0,
                            completion_tools=['evaluate_on_dev'], max_turns=2)
    session.archive.add('model_started', dict(turn=1, provider_start_seq=0))
    assert session.run() == 'resumed'
    assert len(session.archive.of('model_started')) == 1
    assert budget.summary()['charged_tokens'] == 2


def test_stage3_suite_resumes_and_reports_in_priority_order(tmp_path):
    from cef.run_stage3_suite import ARMS, main

    calls = []

    def launch(command):
        folder = Path(command[command.index('--run-dir') + 1])
        calls.append(folder.name)
        assert command[command.index('--workers') + 1] == '16' and '--eval-external' in command
        if len(calls) == 1:
            return 19
        _record_suite_arm(folder, 102 if folder.name == '01_ours' else 101)
        return 0

    flags = ['--suite-dir', str(tmp_path), '--workers', '16', '--only', '07_legacy_seed,01_ours']
    assert main(flags, launch=launch) == 1
    assert calls == ['01_ours', '07_legacy_seed']
    assert main(flags, launch=launch) == 0
    assert calls == ['01_ours', '07_legacy_seed', '01_ours']
    progress = json.loads((tmp_path / 'suite_progress.json').read_text(encoding='utf-8'))
    assert list(progress['arms']) == list(ARMS)
    assert progress['arms']['01_ours']['status'] == 'complete'
    assert progress['arms']['07_legacy_seed']['status'] == 'complete'
    report = (tmp_path / 'LEADERBOARD.txt').read_text(encoding='utf-8')
    assert '07_legacy_seed | 60/0/0' in report
    assert '数组改造测试' in report and len(report.splitlines()) <= 120
    # A progress entry cannot stand in for a missing external receipt.
    (tmp_path / '07_legacy_seed' / 'external' / 'summary.json').unlink()
    assert main(flags, launch=launch) == 0
    assert calls[-1] == '07_legacy_seed' and len(calls) == 4


def _record_suite_arm(folder, objective, *, identity=None):
    from cef.store import canonical
    from cef.task_tools import _atomic

    training = Archive(folder / 'training')
    source = f'def solve(instance, time_limit_s, seed):\n    return {objective}\n'
    sid = training.source(source)
    profile = dict(seed=2025, workers=16, seconds=60.0)
    if not training.records:
        training.add('stage3_identity', identity or dict(profile=profile))
        entry = dict(source_id=sid, design_blueprint='数组改造测试')
        training.add('stage3_round', dict(round=1, parent=None, complement=None, entry=entry, delivery=sid))
        training.add('stage3_delivery', dict(status='locked', source_id=sid, budget={}, convergence=[],
                                              ranking=[dict(source_id=sid, source_lines=2)]))
    buckets = dict.fromkeys(('<200', '200-499', '500-999', '>=1000'), dict(mean_gap_pct=objective - 100))
    ext = dict(source_id=sid, valid=True, count=60, mean_gap_pct=objective - 100, by_city_count=buckets,
               workers=16, seconds=60, evaluation_seed=2025)
    out = folder / 'external' / 'by_source' / sid
    metric = 'tsplib_original_distance_v1'
    cases = [dict(instance_id=str(i), seed=2025, reference=100, objective=objective, valid=True) for i in range(60)]
    _atomic(out / 'solver.py', source)
    _atomic(out / 'freeze.json', canonical(dict(source_hash=sid, repeats=1, seconds=60, workers=16,
                                               benchmark=[dict(evaluation_metric=metric)] * 60)))
    _atomic(out / 'summary.json', canonical(dict(source_hash=sid, valid=True, count=60,
                                                evaluation_metric=metric, cases=cases)))
    _atomic(folder / 'external' / 'summary.json', canonical(ext))


def test_same_init_suite_reuses_reference_and_resumes_incomplete_arm(tmp_path, monkeypatch, capsys):
    from cef import stage3_evolve
    from cef.run_stage3_suite import main
    from cef.stage3_report import main as report

    origin, reuse, suite = (tmp_path / name for name in ('previous', 'finished', 'suite'))
    profile = dict(seed=2025, workers=16, seconds=60.0)
    frozen = dict(task='tsp', version=stage3_evolve.VERSION, seed_source='zero', dry_run=False, profile=profile,
                  board_sha256='board-hash', rounds=0, per_round_tokens=0, total_token_budget=1200000,
                  max_case_evals=768, mode='exec_aware', disable_whitebox=False, disable_archive_summary=False,
                  scorer='relative_best', allow_scientific=False)
    initial = dict(source_dir=str(origin), snapshot_sha256='first-three-solvers', source_ids=['a', 'b', 'c'],
                   board_sha256=frozen['board_sha256'], measurement_identity=dict(hardware_tag='host'),
                   charged_case_evals=208, billed_tokens=212457, total_solver_cpu_s=12003.0, prior_wall_s=900.0)
    Archive(origin / 'training').add('stage3_identity', frozen)
    _record_suite_arm(reuse, 100, identity=dict(frozen, init_from=dict(initial, source_dir='/root/archived')))
    ready = suite / '04_no_whitebox'
    _record_suite_arm(ready, 100, identity=dict(frozen, init_from=initial, disable_whitebox=True))
    monkeypatch.setattr(stage3_evolve, 'init_plan', lambda *_: (dict(metadata=initial), True))
    protected = {p: p.read_bytes() for folder in (origin, reuse, ready)
                 for p in folder.rglob('*') if p.is_file()}
    flags = ['--suite-dir', str(suite), '--workers', '16', '--init-from', str(origin), '--reuse-ours', str(reuse)]
    calls = []

    def launch(command):
        folder = Path(command[command.index('--run-dir') + 1])
        calls.append(folder.name)
        assert command[command.index('--init-from') + 1] == str(origin)
        assert command[command.index('--rounds') + 1] == '0'
        assert '--eval-external' in command
        mode = command[command.index('--mode') + 1]
        scorer = command[command.index('--scorer') + 1] if '--scorer' in command else 'relative_best'
        identity = dict(frozen, mode=mode, scorer=scorer, init_from=initial,
                        disable_archive_summary='--disable-archive-summary' in command)
        _record_suite_arm(folder, 101, identity=identity)
        if len(calls) == 1:
            (folder / 'external' / 'summary.json').unlink()
            return 130
        return 0

    assert main(flags + ['--dry-run'], launch=lambda _: pytest.fail('dry-run dispatched an arm')) == 0
    assert not (suite / 'suite_progress.json').exists()
    assert main(flags, launch=launch) == 130
    assert calls == ['02_blackbox']
    first_checkpoint = json.loads((suite / 'suite_progress.json').read_text(encoding='utf-8'))
    assert first_checkpoint['arms']['02_blackbox']['status'] == 'interrupted'
    assert main(flags, launch=launch) == 0
    assert calls == ['02_blackbox', '02_blackbox', '05_no_summary', '06_borda', '07_raw_mean']
    report(['--suite-dir', str(suite)])
    displayed = capsys.readouterr().out
    assert '同题对比 01_ours_v4' in displayed
    assert '05_no_summary | 0/0/60' in displayed and '起步 | 208 题次' in displayed
    assert protected == {p: p.read_bytes() for p in protected}

    monkeypatch.setattr(stage3_evolve, 'init_plan',
                        lambda *_: (dict(metadata=dict(initial, snapshot_sha256='changed')), True))
    with pytest.raises(ValueError, match='initialization'):
        main(flags, launch=lambda _: pytest.fail('an unrelated reference must not start a suite'))



def test_tsp_final_suite_runs_nine_arms_in_order_and_reuses_locked_results(tmp_path, monkeypatch, capsys):
    from cef import stage3_evolve
    from cef.run_stage3_suite import main
    from cef.stage3_report import main as report

    origin, reuse, suite = (tmp_path / name for name in ('origin', 'published', 's3_v4_tsp_final'))
    profiles = {seed: dict(seed=seed, workers=16, seconds=60.0) for seed in (2025, 2026, 2027)}
    boards = {seed: stage3_evolve.Stage3Materials('tsp', seed, dry_run=False) for seed in profiles}
    board_hashes = {seed: digest(canonical(list(board.cases.items()))) for seed, board in boards.items()}
    assert len(set(board_hashes.values())) == 3
    frozen = dict(task='tsp', version=stage3_evolve.VERSION, seed_source='zero', dry_run=False,
                  profile=profiles[2025], board_sha256=board_hashes[2025], rounds=0, per_round_tokens=0,
                  total_token_budget=1200000, max_case_evals=768, mode='exec_aware', disable_whitebox=False,
                  disable_archive_summary=False, scorer='relative_best', allow_scientific=False)
    initial = dict(source_dir=str(origin), snapshot_sha256='frozen-common-initialization',
                   board_sha256=board_hashes[2025], charged_case_evals=208, billed_tokens=212457,
                   total_solver_cpu_s=12003.0, prior_wall_s=900.0)
    Archive(origin / 'training').add('stage3_identity', frozen)
    _record_suite_arm(reuse, 100, identity=dict(frozen, init_from=initial))
    monkeypatch.setattr(stage3_evolve, 'init_plan', lambda *_: (dict(metadata=initial), True))
    original = {p: p.read_bytes() for folder in (origin, reuse) for p in folder.rglob('*') if p.is_file()}

    plan = [
        ('02_blackbox_sameinit', 2025, 'blackbox', 'relative_best', True, None),
        ('04_no_whitebox_sameinit', 2025, 'exec_aware', 'relative_best', True, '--disable-whitebox'),
        ('05_no_summary_sameinit', 2025, 'exec_aware', 'relative_best', True, '--disable-archive-summary'),
        ('06_borda_sameinit', 2025, 'exec_aware', 'borda', True, None),
        ('07_raw_mean_sameinit', 2025, 'exec_aware', 'raw_mean', True, None),
        ('08_ours_full_s2026', 2026, 'exec_aware', 'relative_best', False, None),
        ('09_ours_full_s2027', 2027, 'exec_aware', 'relative_best', False, None),
        ('10_best_of_n_v4', 2025, 'best_of_n', 'relative_best', False, None),
        ('11_legacy_seed_v4', 2025, 'exec_aware', 'relative_best', False, '--seed-source'),
    ]
    by_name = {row[0]: row for row in plan}
    calls = []

    class PowerCut(BaseException):
        pass

    def launch(command):
        def arg(name):
            return command[command.index(name) + 1]

        folder = Path(arg('--run-dir'))
        name = folder.name
        calls.append(folder)
        _, seed, mode, scorer, inherited, extra = by_name[name]
        assert (arg('--search-seed'), arg('--mode'), arg('--scorer')) == (str(seed), mode, scorer)
        assert (arg('--workers'), arg('--rounds'), arg('--max-case-evals'),
                arg('--total-token-budget')) == ('16', '0', '768', '1200000')
        assert '--eval-external' in command and '--dry-run' not in command
        assert ('--init-from' in command) == inherited
        assert ('--disable-whitebox' in command) == (extra == '--disable-whitebox')
        assert ('--disable-archive-summary' in command) == (extra == '--disable-archive-summary')
        assert ('--seed-source' in command) == (extra == '--seed-source')
        identity = dict(frozen, profile=profiles[seed], board_sha256=board_hashes[seed], mode=mode, scorer=scorer,
                        disable_whitebox=extra == '--disable-whitebox',
                        disable_archive_summary=extra == '--disable-archive-summary')
        if inherited:
            assert arg('--init-from') == str(origin)
            identity['init_from'] = initial
        if extra == '--seed-source':
            assert arg(extra) == 'cef/seeds/tsp.py'
            identity['seed_source'] = digest((stage3_evolve.ROOT / arg(extra)).read_text(encoding='utf-8'))
        _record_suite_arm(folder, 101, identity=identity)
        if len(calls) == 6:
            (folder / 'external' / 'summary.json').unlink()
            raise PowerCut()
        return 0

    flags = ['--tsp-final', '--suite-dir', str(suite), '--init-from', str(origin), '--reuse-ours', str(reuse)]
    assert main(flags + ['--dry-run'], launch=lambda _: pytest.fail('preflight launched a model arm')) == 0
    assert not suite.exists()
    output = capsys.readouterr().out
    assert '01_ours_s2025 | skip complete' in output
    assert 'external=60 cases | external_seed=2025' in output
    assert 'search_seed=2026 | solver_seed=2026 | 64 verified cases' in output
    assert 'search_seed=2027 | solver_seed=2027 | 64 verified cases' in output
    displayed_order = [row.split(' | ')[1] for row in output.splitlines() if row.startswith('Suite | ')]
    assert displayed_order == ['01_ours_s2025', *by_name]

    with pytest.raises(PowerCut):
        main(flags, launch=launch)
    first = json.loads((suite / 'suite_progress.json').read_text(encoding='utf-8'))
    assert list(first['arms']) == ['01_ours_s2025', *by_name]
    assert first['arms']['08_ours_full_s2026']['status'] == 'running'
    facts = calls[-1] / 'training' / 'facts.jsonl'
    locked = facts.read_bytes()
    assert main(flags, launch=launch) == 0
    assert facts.read_bytes() == locked
    assert [p.name for p in calls] == [*list(by_name)[:6], *list(by_name)[5:]]
    assert main(flags, launch=lambda _: pytest.fail('completed arms were re-dispatched')) == 0
    assert not (suite / '01_ours_s2025').exists()
    report(['--suite-dir', str(suite)])
    displayed = capsys.readouterr().out
    assert '同题对比 01_ours_s2025' in displayed and '09_ours_full_s2027 | 0/0/60' in displayed
    assert original == {p: p.read_bytes() for p in original}


def test_stage3_restarts_after_torn_first_training_receipt(tmp_path):
    from cef.stage3_evolve import main

    (tmp_path / '.stage3.lock').touch()
    training = tmp_path / 'training'
    training.mkdir()
    (training / 'facts.jsonl').write_bytes(b'{"seq":0,"kind":"stage3_ident')
    args = ['--dry-run', '--run-dir', str(tmp_path), '--rounds', '1', '--max-case-evals', '256']
    first = main(args)
    assert first['status'] == 'locked' and first['budget']['case_evals'] == 256
    assert len(list(training.glob('torn_tail_*.bin'))) == 1
    assert main(args) == first



def test_stage3_process_lock_releases_on_abrupt_exit(tmp_path):
    import subprocess
    import sys

    from cef.store import process_lock

    lock = tmp_path / '.stage3.lock'
    program = (
        'import os, sys\n'
        'from pathlib import Path\n'
        'from cef.store import process_lock\n'
        'with process_lock(Path(sys.argv[1])):\n'
        '    print("locked", flush=True)\n'
        '    sys.stdin.readline()\n'
        '    os._exit(17)\n'
    )
    with subprocess.Popen([sys.executable, '-B', '-c', program, str(lock)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as child:
        try:
            assert child.stdout.readline().strip() == 'locked'
            with pytest.raises(FileExistsError):
                with process_lock(lock):
                    pytest.fail('an active lock must exclude a second writer')
        finally:
            child.communicate('\n', timeout=10)
        assert child.returncode == 17
    assert lock.is_file()
    with process_lock(lock):
        assert lock.is_file()



def test_v4_relative_best_handles_zero_illegal_direction_and_historical_records():
    from cef.stage3_rules import borda_rank

    pool = {'a': dict(values={'x': 2, 'y': 0, 'z': None}),
            'b': dict(values={'x': 4, 'y': 1, 'z': 7})}
    history = [('x', 1), ('y', 0), ('z', 7), ('outside', -1)]
    ranked = {r['source_id']: r for r in borda_rank(pool, scorer='relative_best', history=history)}
    assert ranked['a']['relative_best'] == pytest.approx((.5 + 1) / 3)
    assert ranked['b']['relative_best'] == pytest.approx((.25 + .5 + 1) / 3)
    ranked = {r['source_id']: r for r in borda_rank(pool, 'maximize', scorer='relative_best',
                                                  history=[('x', 8), ('y', 2), ('z', 14)])}
    assert ranked['a']['relative_best'] == pytest.approx(.25 / 3)
    assert ranked['b']['relative_best'] == pytest.approx(.5)
    zeros = {'a': dict(values={'x': 0}), 'b': dict(values={'x': 0})}
    assert all(r['relative_best'] == 0 for r in borda_rank(zeros, 'maximize', scorer='relative_best'))
    ranked = borda_rank(pool, scorer='relative_best', history=[('y', -1)])
    assert all(r['relative_best'] == r['borda'] and r['effective_scorer'] == 'borda' for r in ranked)


def test_v4_primary_prefers_the_score_and_rotates_only_at_the_top_tie():
    from cef.stage3_rules import select_primary

    pool = {'top': dict(values={'a': 1.0}, ast_nodes=2),
            'unused': dict(values={'a': 2.0}, ast_nodes=1),
            'tie': dict(values={'a': 1.0}, ast_nodes=3)}
    assert select_primary(pool, 'minimize', tried={'top': 2, 'tie': 1}) == 'tie'
    assert select_primary(pool, 'minimize', tried={'top': 2, 'tie': 2}) == 'top'
    pool.pop('tie')
    assert select_primary(pool, 'minimize', tried={'top': 2}) == 'top'
    assert select_primary(pool, 'minimize', stagnation={'top': 1}) == 'top'
    assert select_primary(pool, 'minimize', stagnation={'top': 2}) == 'unused'
    assert select_primary(pool, 'minimize', stagnation={'top': 2}, max_stagnation=3) == 'top'
    assert select_primary(pool, 'minimize', stagnation={'top': 3, 'unused': 2}) == 'top'


def test_stage3_parent_rotation_replays_after_two_unadmitted_rounds(tmp_path, monkeypatch):
    from cef import stage3_evolve as evo

    original_case = evo.DryRunRunner.case

    def no_improvement(self, source, adapter, instance, seed, **kwargs):
        result = original_case(self, source, adapter, instance, seed, **kwargs)
        if source.count('    solution = list(solution)') in (4, 5):
            return dict(result, objective=result['objective'] + 100, progress={})
        return result

    monkeypatch.setattr(evo.DryRunRunner, 'case', no_improvement)
    run_dir = tmp_path / 'interrupted'
    args = ['--dry-run', '--workers', '1', '--rounds', '4', '--max-case-evals', '448', '--run-dir']
    uninterrupted = evo.main(args + [str(tmp_path / 'uninterrupted')])
    best = uninterrupted['initializations'][2]['source_id']
    next_best = uninterrupted['initializations'][1]['source_id']
    first, second, third, fourth = uninterrupted['rounds']
    assert [row['parent'] for row in (first, second, third)] == [best, best, next_best]
    assert [row['stagnation'][best] for row in (first, second)] == [1, 2]
    assert not first['attempt']['admitted'] and not second['attempt']['admitted']
    assert third['attempt']['admitted'] and fourth['parent'] == third['attempt']['source_id']
    assert third['stagnation'][next_best] == third['stagnation'][fourth['parent']] == 0

    original_session = evo.run_session
    original_add = Archive.add

    def interrupt(root, folder, *args, **kwargs):
        if folder.parent.name == 'rounds' and folder.name == '03':
            raise InterruptedError('before the third session')
        return original_session(root, folder, *args, **kwargs)

    def add_legacy_round(self, kind, row):
        if kind == 'stage3_round':
            row = {key: value for key, value in row.items() if key != 'stagnation'}
        return original_add(self, kind, row)

    with monkeypatch.context() as interrupted:
        interrupted.setattr(evo, 'run_session', interrupt)
        interrupted.setattr(Archive, 'add', add_legacy_round)
        with pytest.raises(InterruptedError, match='third session'):
            evo.main(args + [str(run_dir)])
    journal = Archive(run_dir / 'training', read_only=True)
    assert len(journal.of('stage3_round')) == 2
    assert not any('stagnation' in row for row in journal.of('stage3_round'))
    resumed = evo.main(args + [str(run_dir)])
    assert len(resumed['rounds']) == len(uninterrupted['rounds'])
    for expected, actual in zip(uninterrupted['rounds'], resumed['rounds']):
        for key in ('parent', 'attempt', 'stagnation'):
            assert actual[key] == expected[key]
    assert resumed['budget']['case_evals'] == uninterrupted['budget']['case_evals'] == 352


def test_v4_first_full_submission_ends_the_round_and_reuses_the_pilot(tmp_path):
    from cef.stage3_evolve import main

    root = tmp_path / 'v4'
    result = main(['--dry-run', '--run-dir', str(root), '--max-case-evals', '320'])
    assert result['scorer'] == 'relative_best' and result['budget']['case_evals'] == 320
    assert len(result['rounds']) == 2
    assert all(row['attempt']['validation'].startswith('[IMPROVED') for row in result['rounds'])
    for index, row in enumerate(result['rounds'], 1):
        session = Archive(root / f'rounds/{index:02}/session', read_only=True)
        assert [r['call']['function']['name'] for r in session.of('tool_completed')] == [
            'register_solver', 'pilot_check', 'evaluate_on_dev']
        assert row['parent'] and 'complement' not in session.of('identity')[0]['payload']
        assert 'finalize_round' not in {x['function']['name'] for x in session.of('identity')[0]['tools']}


def test_v4_sandbox_allows_ordinary_python_and_stage3_returns_the_runtime_fault(tmp_path):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_evolve import Stage3Materials
    from cef.stage3_tools import Stage3Tools

    materials = Stage3Materials('tsp', 2025, dry_run=True)
    ledger = Stage3Ledger(tmp_path, dict(seconds=1, seed=2025, workers=1),
                          materials, Archive(tmp_path / 'training'), 64)
    tools = Stage3Tools(ledger.sources, Archive(tmp_path / 'research'), ledger, {}, mode='exec_aware')
    script = ('from decimal import Decimal\n'
              'assert Decimal("1") == 1\n'
              'b = bytearray([1, 2]); assert b.__getitem__(0).__lt__(2) and b.__len__() == 2\n'
              'try:\n    raise StopIteration\nexcept StopIteration:\n    print(__name__)')
    assert tools.whitebox_run(script)['error'] is None
    source = ('def solve(instance, time_limit_s, seed):\n'
              '    try:\n        bytearray([1]).__getitem__(0)\n'
              '    except Exception:\n        pass\n'
              '    return bad()\n'
              'def bad():\n    raise RuntimeError("keep exact detail")\n')
    sid = tools.register_solver(source)['source_id']
    check = tools.pilot_check(sid)
    assert not check['valid']
    assert 'RuntimeError: keep exact detail' == check['failure']['violation']
    assert check['failure']['stack'][-1]['lineno'] == 8
    assert len(check['failure']['stack']) <= 3
    with pytest.raises(ValueError, match='line 1'):
        tools.whitebox_run('import os')
    bad = tools.call('register_solver', dict(source='def solve(instance, time_limit_s, seed):\n    break'))
    assert bad['error']['type'] == 'SyntaxError' and bad['error']['line'] == 2


def test_v4_init_from_only_reuses_the_initial_measurements_and_budget(tmp_path):
    from cef.stage3_evolve import main

    run = tmp_path / 'previous'
    original = main(['--dry-run', '--run-dir', str(run), '--max-case-evals', '256'])
    assert len(original['rounds']) == 1
    before = {p.relative_to(run): p.read_bytes() for p in run.rglob('*') if p.is_file()}

    target = tmp_path / 'new'
    arguments = ['--dry-run', '--init-from', str(run), '--run-dir', str(target), '--max-case-evals', '192']
    preflight = main(arguments)
    assert preflight['init_from']['charged_case_evals'] == 192
    assert preflight['init_from']['billed_tokens'] == 90
    assert not target.exists()
    # Use the same dry model with real clone persistence for an isolated test.
    from cef.stage3_evolve import Stage3Materials, Stage3Budget, initial_snapshot, install_initial
    material = Stage3Materials('tsp', 2025, dry_run=True)
    snapshot = initial_snapshot(run, material)
    archive = Archive(target / 'training')
    archive.add('stage3_identity', dict())
    install_initial(archive, snapshot)
    install_initial(Archive(target / 'training'), snapshot)
    assert len(Archive(target / 'measurements').of('measurement')) == 192
    assert len(Archive(target / 'training').of('stage3_initial')) == 3
    assert not Archive(target / 'training').of('stage3_round')
    assert Stage3Budget(Archive(target / 'budget'), 400000).summary()['charged_tokens'] == 90
    assert before == {p.relative_to(run): p.read_bytes() for p in run.rglob('*') if p.is_file()}



def test_v4_rejected_full_board_is_archived_and_next_round_reads_its_result(tmp_path, monkeypatch):
    from cef.stage3_evolve import DryRunRunner, main

    original = DryRunRunner.case
    candidate_cases = 0

    def regress(self, source, adapter, instance, seed, **kwargs):
        nonlocal candidate_cases
        result = original(self, source, adapter, instance, seed, **kwargs)
        if source.count('    solution = list(solution)') == 4:
            candidate_cases += 1
            if candidate_cases > 16:
                result = dict(result, objective=result['objective'] + 100, progress={})
        return result

    monkeypatch.setattr(DryRunRunner, 'case', regress)
    result = main(['--dry-run', '--run-dir', str(tmp_path), '--max-case-evals', '320', '--workers', '1'])
    first, second = result['rounds']
    assert first['attempt']['validation'].startswith('[REGRESSED')
    assert first['parent'] == second['parent']
    candidate = Archive(tmp_path / 'rounds/01/research', read_only=True).of('stage3_vault')[0]
    assert candidate['source_id'] == first['attempt']['source_id']
    assert len(candidate['values']) == 64
    assert candidate['source_id'] not in {entry['source_id'] for entry in result['ranking']}
    state = Archive(tmp_path / 'rounds/02/session', read_only=True).of('identity')[0]['payload']
    assert state['attempt_history'] == [dict(round=1, **first['attempt'])]
    assert all('source' not in row for row in state['archive_summary'])


def test_v4_profile_is_free_but_retains_the_cpu_receipt(tmp_path):
    from cef.fce_measurements import Stage3Ledger
    from cef.stage3_evolve import Stage3Materials
    from cef.stage3_tools import Stage3Tools

    materials = Stage3Materials('tsp', 2025, dry_run=True)
    archive = Archive(tmp_path / 'training')
    ledger = Stage3Ledger(tmp_path, dict(seconds=1, seed=2025, workers=1), materials, archive, 0)
    tools = Stage3Tools(archive, Archive(tmp_path / 'research'), ledger, {}, mode='exec_aware')
    sid = tools.register_solver(materials.task.stage3_source(0))['source_id']
    output = tools.whitebox_run(f'print(profile_run("{sid}", DEV_CASES[0]["instance"], 0.2)["valid"])')
    assert output['error'] is None and output['pages'] == ['True\n']
    assert ledger.case_evals == 0 and ledger.remaining == 0
    assert ledger.archive.of('case_launched')[0]['charged'] is False
    assert ledger.cpu_summary()['diagnostic_cpu_s'] > 0


def test_v4_numpy_is_default_and_optional_scientific_imports_remain_opt_in():
    from cef.fce_whitebox_sandbox import check_script
    from cef.patch import check_source

    def solver(snippet):
        return snippet + '\ndef solve(instance, time_limit_s, seed):\n    return {"solution": []}'

    for snippet in ('import socket', 'x = open("unused")', 'x = f.__globals__', 'import scipy',
                    'from scipy import stats', 'import networkx', 'from networkx import Graph'):
        with pytest.raises(ValueError, match='line 1'):
            check_source(solver(snippet), stage3={})
        with pytest.raises(ValueError, match='line 1'):
            check_script(snippet, stage3={})
    for snippet in ('import numpy', 'from numpy import int64', 'from numpy.linalg import norm'):
        assert check_source(solver(snippet), stage3={})
        assert check_script(snippet, stage3={})
    assert check_source(solver('import scipy'), stage3=dict(allow_scientific=True))
    assert check_script('from networkx import Graph', stage3=dict(allow_scientific=True))


def test_v4_resume_replays_the_frozen_round_after_partial_development_results(tmp_path, monkeypatch):
    from cef.stage3_evolve import DryRunRunner, main

    original = DryRunRunner.case
    calls = 0

    def interrupt(self, source, adapter, instance, seed, **kwargs):
        nonlocal calls
        if source.count('    solution = list(solution)') == 4:
            calls += 1
            if calls == 17:
                raise InterruptedError('interrupted after paying for the pilot')
        return original(self, source, adapter, instance, seed, **kwargs)

    monkeypatch.setattr(DryRunRunner, 'case', interrupt)
    args = ['--dry-run', '--run-dir', str(tmp_path), '--max-case-evals', '256',
            '--workers', '1', '--rounds', '1']
    with pytest.raises(InterruptedError, match='after paying'):
        main(args)
    identity = Archive(tmp_path / 'rounds/01/session', read_only=True).of('identity')[0]
    result = main(args)
    assert calls == 65
    assert result['rounds'][0]['parent'] == identity['payload']['parent']['source_id']
    assert result['budget']['case_evals'] == 256
    assert result['budget']['replayed_case_launches'] == 1
    assert result['budget']['interrupted_tool_recoveries'] == 1
    assert result['budget']['requests'] == 12


@pytest.mark.parametrize('settlement', ['missing', 'usage_only', 'full_response'])
def test_stage3_revives_round_two_after_power_loss(tmp_path, monkeypatch, settlement):
    from cef import stage3_evolve as evo

    original = evo.DryRunModel
    sent = []
    broken = False
    settled_usage = dict(prompt_tokens=7, completion_tokens=5, prompt_cache_hit_tokens=2)

    class JournaledModel(original):
        def __init__(self, *args):
            super().__init__(*args)
            folder = tmp_path / (f'initial/{args[-1]:02}' if args[-1] <= 3 else f'rounds/{args[-1]-3:02}')
            self.archive = Archive(folder / 'provider')

        def exchange(self, messages, tools, role):
            nonlocal broken
            reply = super().exchange(messages, tools, role)
            # Retain independent call identities when exercising multiple turns.
            request = self.archive.add('provider_request', dict(
                role=role, messages_sha256=digest(canonical(messages)), request_parameters=dict(tools=tools)))
            phase = self.archive.root.parent.name
            sent.append((phase, request['data']['messages_sha256']))
            stop = phase == '02' and role == 'thesis' and len(messages) == 6 and not broken
            if stop:
                broken = True
                if settlement == 'usage_only':
                    self.archive.add('charge', dict(resource='llm_tokens', hold_id='provider_2',
                                                   usage_known=True, actual_usage=settled_usage))
                elif settlement == 'full_response':
                    self.archive.add('provider_response', dict(request_seq=request['seq'], **reply))
                raise KeyboardInterrupt('simulated power loss')
            self.archive.add('provider_response', dict(request_seq=request['seq'], **reply))
            return reply

    monkeypatch.setattr(evo, 'DryRunModel', JournaledModel)
    args = ['--dry-run', '--run-dir', str(tmp_path), '--rounds', '2', '--max-case-evals', '320']
    with pytest.raises(KeyboardInterrupt, match='power loss'):
        evo.main(args)
    training = Archive(tmp_path / 'training', read_only=True)
    previous = training.of('stage3_round')
    assert [r['round'] for r in previous] == [1]
    journal = Archive(tmp_path / 'rounds/02/session')
    pending = journal.of('model_started')[-1]
    assert pending['turn'] == 3 and len(journal.of('model_completed')) == 2
    if settlement != 'full_response':
        journal.add('incomplete', dict(reason='unknown started model outcome; missing unique provider response'))
    if settlement == 'missing':
        with (tmp_path / 'rounds/02/provider/facts.jsonl').open('ab') as file:
            file.write(b'{"kind": "provider_response", "data":')
    sent_before = sent.copy()
    cached = Archive(tmp_path / 'measurements', read_only=True).of('measurement')
    assert len(cached) == 272
    result = evo.main(args)
    assert result['rounds'][0]['attempt'] == previous[0]['attempt']
    assert [r['round'] for r in result['rounds']] == [1, 2]
    after = Archive(tmp_path / 'measurements', read_only=True).of('measurement')
    assert after[:len(cached)] == cached and len(after) == result['budget']['case_evals'] == 320
    assert sent[len(sent_before):] == ([] if settlement == 'full_response' else [sent_before[-1]])
    budget = result['budget']
    assert budget['charged_tokens'] == (160 if settlement == 'usage_only' else 150)
    assert budget['interrupted_unknown_usage'] == int(settlement == 'missing')
    assert budget['interrupted_model_recoveries'] == int(settlement != 'full_response')
    resumed = Archive(journal.root, read_only=True)
    assert not resumed.of('incomplete')
    if settlement != 'full_response':
        lost = resumed.of('interrupted_model_recovery')[0]['discarded']
        assert [r['kind'] for r in lost] == ['model_started', 'incomplete']
        assert sorted(r['attempt'] for r in resumed.of('model_request_usage') if r['turn'] == 3) == [2]
    assert evo.main(args) == result


@pytest.mark.parametrize('tool', ['pilot_check', 'evaluate_on_dev', 'whitebox_run'])
def test_stage3_revives_only_the_pending_tool(tmp_path, monkeypatch, tool):
    from cef import stage3_evolve as evo
    from cef.stage3_tools import Stage3Tools

    calls = []
    dispatch = Stage3Tools.call

    def interruption(self, name, args):
        if (self.journal.root.parent.name == '02' and not self.cold
                and name in ('pilot_check', 'evaluate_on_dev', 'whitebox_run')):
            calls.append(name)
            if name == tool and calls.count(name) == 1:
                if tool == 'whitebox_run':
                    # Diagnostic evidence is committed before the enclosing tool returns.
                    dispatch(self, name, args)
                raise KeyboardInterrupt('tool interrupted')
        return dispatch(self, name, args)

    monkeypatch.setattr(Stage3Tools, 'call', interruption)

    if tool == 'whitebox_run':
        original_exchange = evo.DryRunModel.exchange
        def add_whitebox(self, messages, tools, role):
            if role == 'thesis' and 'layout 5.' in self.blueprint:
                saved = [m for m in messages if m['role'] == 'tool']
                if len(saved) == 1:
                    return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=7, completion_tokens=5),
                                message=dict(role='assistant', content='', tool_calls=[
                                    dict(id='diag', type='function', function=dict(name='whitebox_run',
                                         arguments=canonical(dict(script='print(sum(range(10)))'))))]))
                if len(saved) >= 2:
                    messages = [m for m in messages if m.get('tool_call_id') != 'diag']
            return original_exchange(self, messages, tools, role)
        monkeypatch.setattr(evo.DryRunModel, 'exchange', add_whitebox)

    args = ['--dry-run', '--run-dir', str(tmp_path), '--rounds', '2', '--max-case-evals', '320']
    with pytest.raises(KeyboardInterrupt, match='tool interrupted'):
        evo.main(args)
    journal = Archive(tmp_path / 'rounds/02/session')
    journal.add('incomplete', dict(reason='unknown started tool execution; refusing to repeat effects'))
    outcome = evo.main(args)
    assert outcome['budget']['interrupted_tool_recoveries'] == 1 and outcome['budget']['case_evals'] == 320
    assert calls.count(tool) == 2 and all(calls.count(name) == 1 for name in set(calls) - {tool})
    session = Archive(journal.root, read_only=True)
    receipt = session.of('interrupted_tool_recovery')[0]
    assert receipt['tool'] == tool and len(session.of('incomplete')) == 0
    assert [row['kind'] for row in receipt['discarded']] == ['tool_started', 'incomplete']
    assert len(session.of('tool_started')) == len({r['call_id'] for r in session.of('tool_started')})
    assert len(outcome['rounds']) == 2


def test_stage3_external_saves_each_case_and_resumes_only_missing_cases(tmp_path, monkeypatch):
    from cef import round_benchmark as benchmark

    rows = [dict(id=f'case-{i}', reference=10., evaluation_metric='tsplib_original_distance_v1') for i in range(60)]
    test = dict(instances=rows, test_repeats=1, evaluation_seeds={f"{row['id']}:0": 2025 for row in rows})
    config = dict(solver_time_limit_s=60, evaluation_workers=1)
    seen = []
    def score(self, source, adapter, cid, seed):
        seen.append(cid)
        if len(seen) == 31:
            raise KeyboardInterrupt('external worker interrupted')
        return dict(valid=True, objective=11.0, seed=seed)
    monkeypatch.setattr(benchmark, 'audit_test', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(benchmark.TaskAdapter, 'load', lambda self, row: row['id'])
    monkeypatch.setattr(benchmark.Runner, 'case', score)
    with pytest.raises(KeyboardInterrupt, match='external worker'):
        benchmark.evaluate_snapshot('source', config, test, tmp_path, retry_interrupted=True, stage3={})
    first = {p.name: p.read_bytes() for p in tmp_path.glob('*_0.json')}
    assert len(first) == 30 and not (tmp_path / 'summary.json').exists()
    (tmp_path / 'case-30_0.json').write_bytes(b'{"instance_id":')
    result = benchmark.evaluate_snapshot('source', config, test, tmp_path, retry_interrupted=True, stage3={})
    assert result['count'] == 60 and result['valid'] and len(seen) == 61
    assert seen.count('case-30') == 2 and all(seen.count(row['id']) == 1 for row in rows if row['id'] != 'case-30')
    assert first == {name: (tmp_path / name).read_bytes() for name in first}
    assert len(list(tmp_path.glob('case-30_0.json.interrupted.*.bin'))) == 1



def test_stage3_recovery_can_itself_be_interrupted_and_keep_the_attempts_distinct(tmp_path):
    from cef.stage3_evolve import Stage3Budget, Stage3Session

    provider = Archive(tmp_path / 'provider')
    sessions = tmp_path / 'rounds/02'
    usage = dict(prompt_tokens=1, completion_tokens=1)
    requests = []

    class Model:
        archive = provider

        def exchange(self, messages, tools, role):
            key = digest(canonical(messages))
            requests.append(key)
            row = provider.add('provider_request', dict(role=role, messages_sha256=key,
                                                       request_parameters=dict(tools=tools)))
            if len(requests) < 3:
                raise KeyboardInterrupt('interrupted again')
            reply = dict(finish_reason='tool_calls', usage=usage, message=dict(role='assistant', content='',
                tool_calls=[dict(id='done', type='function', function=dict(name='evaluate_on_dev', arguments='{}'))]))
            provider.add('provider_response', dict(request_seq=row['seq'], **reply))
            return reply

    def session():
        budget = Stage3Budget(Archive(tmp_path / 'budget'), total=10)
        return Stage3Session(sessions, Model(), [dict(function=dict(name='evaluate_on_dev'))],
                             lambda *_: dict(task_completion=dict(accepted=True, value='done')), role='thesis',
                             system='test', payload={}, max_turns=2, compact_journal=True, budget=budget,
                             token_limit=0, completion_tools=['evaluate_on_dev'], scope='rounds/02')

    for _ in range(2):
        with pytest.raises(KeyboardInterrupt, match='interrupted again'):
            session().run()
    resumed = session()
    assert resumed.run() == 'done'
    assert len(requests) == 3 and len(set(requests)) == 1
    assert resumed.budget.summary()['interrupted_unknown_usage'] == 2
    assert resumed.budget.summary()['interrupted_model_recoveries'] == 2
    assert resumed.budget.summary()['charged_tokens'] == 2
    assert [row['attempt'] for row in resumed.archive.of('interrupted_model_recovery')] == [1, 2]
    assert resumed.archive.of('model_request_usage')[0]['attempt'] == 3
