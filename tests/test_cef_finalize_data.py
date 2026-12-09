"""Offline acceptance of Data validation, round limits and token observations."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cef import integrated_data, tool_session
from cef.billing import summarize_usage
from cef.ledger import BudgetLedger
from cef.model import Model
from cef.store import Archive
from cef.task_experiments import TaskExperiments
from test_cef_measured_loop import fixture
from test_cef_network_reconnect import RecordedModel
from test_cef_tool_session import FakeModel, TOOLS, response


def test_keep_normalizes_metadata_but_rejects_replacement():
    engine = SimpleNamespace(config={'exploration_efficiency_v1': True},
                             known_evidence_ids=lambda: {'evidence:one'})
    value = dict(action='keep_current', reason='measured equality', evidence_ids=['evidence:one'])
    extra = dict(value, action=' Retain ', summary='No substantive change', rules=[])
    assert integrated_data.is_keep_current(extra)
    assert integrated_data.validate_keep_current(extra, engine) == value
    with pytest.raises(ValueError, match='cannot also propose replacement rules'):
        integrated_data.validate_keep_current(dict(value, rules=[{'name': 'replacement'}]), engine)


def test_data_validation_receipts_include_one_line_proposal(tmp_path):
    engine, tools, _, context = fixture(tmp_path)
    tools.data_candidate_example = integrated_data.data_candidate_example
    tools.enable_data_measurement(TaskExperiments(engine, tools, context).measure_data_candidate)
    tools.submit = lambda path: json.loads(path.read_text(encoding='utf-8'))
    rejected = [tools.dispatch('submit_candidate', dict(content='{')),
                tools.dispatch('submit_candidate', dict(path='missing.json')),
                tools.dispatch('measure_data_candidate', dict(candidate_path='candidate.json', case_indices=[99]))]
    for result in rejected:
        assert not result['ok']
        example = result['minimal_valid_json']
        assert len(example.splitlines()) == 1
        assert integrated_data.normalize_rules(json.loads(example))


def test_generator_geometry_describes_measured_paired_coordinates(tmp_path):
    engine, tools, _, context = fixture(tmp_path)
    engine.config['data_discrimination_v1'] = True
    parent = engine.candidates()['warm_start']['source_hash']
    witness = engine.archive.source('def solve(instance,time_limit_s,seed):\n    return {"solution":list(reversed(range(len(instance["distance_matrix"])) ))}\n')
    context['payload']['comparison_sources'] = [parent, witness]
    points = [[0., 0.], [.25, 0.], [.5, 0.], [.75, 0.], [1., 0.]]
    context['settings']['n_cities'] = len(points)
    with patch('cef.instance_design.generate_coordinates', return_value=points):
        result = TaskExperiments(engine, tools, context).measure_data_candidate('candidate.json', [0])
    assert result['ok']
    geometry = result['cases'][0]['geometry']
    assert geometry['legal'] and geometry['unique_points'] == 5
    assert geometry['coordinate_bounds'] == {'x': [0., 1.], 'y': [0., 0.]}
    assert geometry['nearest_neighbor_distance_quartiles'] == {'p25': .25, 'p50': .25, 'p75': .25}


def test_round_budget_shares_algorithm_slots_across_tasks_and_restart(tmp_path):
    path = tmp_path/'search'
    archive = Archive(path)
    budget = tool_session.RoundRequestBudget(archive, 1, 'algorithm', 4)
    replies = [response('check', call_id='check1'), response(call_id='done1')]
    model = FakeModel(replies)
    assert make_session(tmp_path/'plan', model, budget, role='planner').run() == 7
    assert 'remaining' not in model.messages[0][-1]['content']
    assert '3' in model.messages[1][-1]['content'] and 'remaining' in model.messages[1][-1]['content']

    restarted = Archive(path)
    budget = tool_session.RoundRequestBudget(restarted, 1, 'algorithm', 4)
    editor = FakeModel([response('check', call_id='check2'), response('check', call_id='check3')])
    with pytest.raises(tool_session.TaskBlocked, match='round.*request limit'):
        make_session(tmp_path/'edit', editor, budget).run()
    assert len(editor.messages) == 2
    assert '1' in editor.messages[-1][-1]['content'] and 'submit' in editor.messages[-1][-1]['content'].lower()
    with pytest.raises(tool_session.TaskBlocked):
        make_session(tmp_path/'edit', FakeModel([]), budget).run()
    assert len(restarted.of('round_model_request')) == 4

    other = tool_session.RoundRequestBudget(restarted, 1, 'data', 1)
    assert make_session(tmp_path/'data', FakeModel([response()]), other, role='data_designer').run() == 7
    next_round = tool_session.RoundRequestBudget(restarted, 2, 'algorithm', 1)
    assert make_session(tmp_path/'next', FakeModel([response()]), next_round).run() == 7


def test_transport_retries_consume_the_same_hard_round_budget(tmp_path):
    archive = Archive(tmp_path/'search')
    budget = tool_session.RoundRequestBudget(archive, 1, 'algorithm', 2)
    model = RecordedModel(tmp_path, ['APIConnectionError: EOF', 'RemoteProtocolError: incomplete'])
    session = make_session(tmp_path/'edit', model, budget)
    with patch('time.sleep') as sleep, pytest.raises(tool_session.TaskBlocked, match='round.*request limit'):
        session.run()
    assert model.calls == 2
    assert len(archive.of('round_model_request')) == 2
    assert len(session.archive.of('model_request_usage')) == 2
    assert [row['token_usage']['total_tokens'] for row in session.archive.of('model_request_usage')] == [None, None]
    assert sleep.call_count == 2


@pytest.mark.parametrize('role', ['planner', 'data_designer'])
def test_provider_and_task_journals_preserve_token_breakdown(tmp_path, monkeypatch, role):
    monkeypatch.setenv('CEF_TEST_KEY', 'offline-test')
    archive = Archive(tmp_path/'search')
    ledger = BudgetLedger(archive, {}, enforce_limits=False)
    config = dict(endpoint='https://example.invalid', api_key_env='CEF_TEST_KEY', route='direct',
                  model_snapshot='test', wire_api='chat_completions', provider='test',
                  model_sampling={}, max_output_tokens=20, request_timeout_s=2, stop_rule='iterations')
    model = Model(config, archive, ledger)

    async def receive(request, timeout, state):
        state.update(message=response()['message'], finish='tool_calls', usage=dict(prompt_tokens=15,
                     completion_tokens=9, prompt_cache_hit_tokens=5, prompt_cache_miss_tokens=10,
                     completion_tokens_details={'reasoning_tokens': 4}))

    monkeypatch.setattr(model, '_receive_native', receive)
    session = make_session(tmp_path/'task', model, role=role)
    assert session.run() == 7
    expected = dict(input_tokens=15, cache_hit_tokens=5, cache_miss_tokens=10,
                    output_tokens=9, reasoning_tokens=4, total_tokens=24)
    assert archive.of('provider_response')[-1]['token_usage'] == expected
    assert session.archive.of('model_request_usage')[-1]['token_usage'] == expected
    totals = summarize_usage(archive.of('charge'))
    assert totals['known_cache_miss_tokens'] == 10
    assert totals['known_reasoning_tokens'] == 4


def test_missing_provider_details_are_recorded_as_unknown(tmp_path):
    model = FakeModel([dict(response(), usage=dict(prompt_tokens=4, completion_tokens=2))])
    session = make_session(tmp_path/'task', model)
    assert session.run() == 7
    usage = session.archive.of('model_request_usage')[-1]['token_usage']
    assert usage['cache_hit_tokens'] is None
    assert usage['cache_miss_tokens'] is None
    assert usage['reasoning_tokens'] is None
    assert usage['total_tokens'] == 6


def make_session(root, model, budget=None, *, role='editor'):
    options = {} if budget is None else {'round_budget': budget}
    return tool_session.ToolSession(root, model, TOOLS,
        lambda name, args: dict(accepted=name == 'submit_candidate', value=7),
        role=role, system='test', payload={}, runtime_v2=True, **options)


def test_malformed_native_data_tool_arguments_get_a_correction(tmp_path):
    model = FakeModel([response(args='{', call_id='bad_arguments'), response(call_id='fixed')])
    session = tool_session.ToolSession(tmp_path/'task', model, TOOLS,
        lambda name, args: dict(accepted=True, value=7), role='data_designer',
        system='test', payload={}, runtime_v2=True,
        data_candidate_example=lambda **kwargs: '{"rules":[]}')
    assert session.run() == 7
    assert session.archive.of('tool_completed')[0]['result']['minimal_valid_json'] == '{"rules":[]}'


def test_resume_adopts_durable_last_provider_response_with_budget_warning(tmp_path):
    archive = Archive(tmp_path/'search')
    budget = tool_session.RoundRequestBudget(archive, 1, 'algorithm', 1)
    model = RecordedModel(tmp_path, [response()])
    session = make_session(tmp_path/'edit', model, budget)
    original_add = session.archive.add

    def interrupt(kind, data):
        if kind == 'model_completed':
            raise KeyboardInterrupt()
        return original_add(kind, data)

    session.archive.add = interrupt
    with pytest.raises(KeyboardInterrupt):
        session.run()
    assert make_session(tmp_path/'edit', model, budget).run() == 7
    assert model.calls == 1
    assert len(session.archive.of('model_request_usage')) == 1


def test_last_failed_dispatch_reports_exhausted_cap_on_resume(tmp_path):
    archive = Archive(tmp_path/'search')
    budget = tool_session.RoundRequestBudget(archive, 1, 'algorithm', 1)
    model = RecordedModel(tmp_path, ['APIStatusError: unavailable'])
    session = make_session(tmp_path/'edit', model, budget)
    with pytest.raises(tool_session.TaskBlocked, match='round.*request limit'):
        session.run()
    with pytest.raises(tool_session.TaskBlocked, match='round.*request limit'):
        make_session(tmp_path/'edit', model, budget).run()
    assert session.archive.of('blocked')[-1]['cause'] == 'round_request_limit'
    assert model.calls == 1

def test_data_task_accepts_normalized_alias_after_validation_failure(tmp_path):
    from cef.tool_agents import run_data_task
    from test_cef_exploration_efficiency import data_payload, enabled_fixture
    from test_cef_runtime_v2 import Fake, reply

    engine, _, _, context = enabled_fixture(tmp_path)
    engine.config.update(solver_submission_v1=True, data_max_turns=2)
    invalid = dict(action='keep', evidence_ids=[])
    corrected = dict(action='retain', reason='current set remains suitable', evidence_ids=[],
                     rules=[], note='supplement kept after checking validity')
    model = Fake([reply('submit_candidate', dict(content=json.dumps(invalid)), 1),
                  reply('submit_candidate', dict(content=json.dumps(corrected)), 2)])
    accepted = run_data_task(engine, model, data_payload(engine, context),
                             context['root'], context['settings'])
    assert accepted == dict(action='keep_current', reason=corrected['reason'], evidence_ids=[])
    tool_message = next(m for m in model.messages[-1] if m['role'] == 'tool')
    hint = json.loads(tool_message['content'])['minimal_valid_json']
    assert len(hint.splitlines()) == 1
    assert integrated_data.is_keep_current(json.loads(hint))
    assert len(engine.archive.of('round_model_request')) == 2
