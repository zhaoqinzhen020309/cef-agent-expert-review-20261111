import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cef.patch import compose, digest
from cef.task_tools import TaskTools
from cef.task_experiments import TaskExperiments
from cef.tool_agents import run_algorithm_task
from test_cef_measured_loop import fixture
from test_cef_alternating import AlgorithmFake
from test_cef_tool_agents import NativeFake


def algorithm_fixture(tmp_path):
    engine, tools, proposal, context = fixture(tmp_path)
    engine.config.update(research_workflow_tools_v1=True, exploration_efficiency_v1=True)
    engine.ledger.reserve('parent', len(engine.rows))
    engine.evaluate({'P':'warm_start'}, 'parent', 'parent')
    parent = engine.candidates()['warm_start']
    decision = dict(action='revise', edit_count=2, parent_or_target_id='warm_start',
                    proposed_intents=['A', 'B'], evidence_ids=[], previous_event_update=[])
    payload = engine.editor_context('warm_start', decision, 2)
    package = AlgorithmFake().call('editor', payload)
    source = compose(payload['parent_code'], package)['PAB']
    source_id = 'source:' + engine.archive.source(source)
    return engine, package, source_id


def test_native_complete_submission_reaches_real_formal_evaluation_without_editor(tmp_path):
    engine, package, source_id = algorithm_fixture(tmp_path)
    engine.config['agent_tool_loop_v1'] = True
    model = NativeFake([
        ('submit_solver_candidate', dict(parent_id='warm_start', source_id=source_id,
                                        package=package)),
    ])
    decision = run_algorithm_task(engine, model, 'planner', engine.state(), 'step_native:planner')
    assert decision['prepared_package'] == package
    assert decision['candidate_source_id'] == source_id
    engine.model = SimpleNamespace(call=lambda *a: pytest.fail('Editor must not run'))
    with patch.object(engine.runner, 'case', wraps=engine.runner.case) as actual:
        engine.package(decision, 'step_native')
    measured = [digest(c.args[0]) for c in actual.call_args_list]
    assert measured and set(measured) == {source_id[7:]}
    assert engine.archive.of('package')[-1]['package'] == package


def test_complete_submission_rejects_mismatched_actual_source(tmp_path):
    from cef.workflow_tools import solver_decision
    engine, package, source_id = algorithm_fixture(tmp_path)
    wrong = 'source:' + engine.candidates()['warm_start']['source_hash']
    with pytest.raises(ValueError, match='source'):
        solver_decision(engine, 'warm_start', wrong, package)


def test_ordinary_submission_accepts_complete_draft_using_registered_parent(tmp_path):
    engine, package, source_id = algorithm_fixture(tmp_path)
    engine.config['agent_tool_loop_v1'] = True
    draft = dict(action='revise', parent_or_target_id='warm_start', candidate_source_id=source_id,
                 prepared_package={k: v for k, v in package.items() if k not in ('parent_id', 'parent_hash')},
                 previous_event_update='Unstructured observation', open_questions=['What happens on larger cases?'])
    model = NativeFake([('submit_candidate', dict(content=json.dumps(draft)))])
    decision = run_algorithm_task(engine, model, 'planner', engine.state(), 'draft:planner')
    assert decision['prepared_package'] == package
    assert decision['candidate_source_id'] == source_id
    assert decision['previous_event_update'] == []
    assert decision['previous_event_note'] == draft['previous_event_update']
    assert decision['open_questions'] == draft['open_questions']


def test_research_update_identifies_the_bad_reference_without_losing_valid_one(tmp_path):
    engine, tools, _, _ = fixture(tmp_path)
    exp = TaskExperiments(engine, tools)
    tools.enable_research(exp)
    engine.archive.add('agent_tool_evidence', dict(evidence_id='execution:measured.comparison.json'))
    parent = 'source:' + engine.candidates()['warm_start']['source_hash']
    request = dict(question='Which version is faster?', candidate_source_id=parent, findings='Check the terminal result',
                   open_questions=[], next_action='submit',
                   evidence_ids=['execution:measured.comparison.json', 'round_feedback_002.json'])
    rejected = tools.dispatch('update_research', request)
    assert rejected['validation_errors'][0]['field'] == 'evidence_ids[1]'
    assert rejected['validation_errors'][0]['value'] == 'round_feedback_002.json'
    assert engine.archive.of('research_update') == []
    accepted = tools.dispatch('update_research', dict(request, evidence_ids=request['evidence_ids'][:1]))
    assert accepted['ok']
    assert engine.archive.of('research_update')[0]['evidence_ids'] == request['evidence_ids'][:1]


def test_formal_event_carries_only_measured_comparisons_for_submitted_source(tmp_path):
    from cef.workflow_tools import solver_decision
    engine, package, source_id = algorithm_fixture(tmp_path)
    comparison = dict(artifact_id='execution:matched.comparison.json', reference_source='source:'+package['parent_hash'],
                      candidate_source=source_id, conditions=dict(evaluation_hash=engine.eval_hash,
                      solver_time_limit_s=8, matched_formal_execution=False),
                      mode='complete run', cases=[dict(id='one', valid=True, candidate_minus_reference_objective=-1.0),
                                                  dict(id='two', valid=False)])
    engine.archive.add('research_comparison', comparison)
    engine.archive.add('research_comparison', dict(comparison, artifact_id='execution:failed.comparison.json',
                                                    cases=[dict(id='one', valid=False)]))
    engine.archive.add('research_comparison', dict(comparison, artifact_id='execution:other.comparison.json',
                                                    candidate_source='source:'+'0'*64))
    engine.archive.add('research_comparison', dict(comparison, artifact_id='execution:past.comparison.json',
                                                    conditions=dict(evaluation_hash='past')))
    decision = solver_decision(engine, 'warm_start', source_id, package)
    evaluate = engine.evaluate
    def check_handoff(*args, **kwargs):
        stored = engine.archive.of('package')[-1]['diagnostic_comparisons']
        assert [item['evidence_id'] for item in stored] == [comparison['artifact_id']]
        return evaluate(*args, **kwargs)
    with patch.object(engine, 'evaluate', side_effect=check_handoff):
        engine.package(decision, 'measured')
    report = engine.comparison_report()[-1]['diagnostic_comparisons']
    assert len(report) == 1 and report[0]['evidence_id'] == comparison['artifact_id']
    assert report[0]['valid_pairs'] == 1 and report[0]['requested_cases'] == 2
    assert report[0]['wins'] == 1 and report[0]['conditions']['matched_formal_execution'] is False


def test_complete_submission_does_not_invent_missing_research_metadata(tmp_path):
    from cef.workflow_tools import solver_decision
    engine, package, source_id = algorithm_fixture(tmp_path)
    del package['edits'][0]['prediction']
    with pytest.raises(ValueError):
        solver_decision(engine, 'warm_start', source_id, package)


def test_inline_rules_measure_exact_saved_proposal_and_original_fixed_seeds(tmp_path):
    engine, tools, proposal, context = fixture(tmp_path)
    engine.config['exploration_efficiency_v1'] = True
    engine.config['data_discrimination_v1'] = True
    parent = engine.candidates()['warm_start']['source_hash']
    other = engine.archive.source(engine.archive.read_source(parent) + '\n# distinct witness\n')
    context['payload']['comparison_sources'] = [parent, other]
    source = proposal['rules'][0].pop('source')
    tools._write('generator.py', source)
    proposal['rules'][0]['source_artifact'] = 'generator.py'
    experiments = TaskExperiments(engine, tools, context)
    result = experiments.measure_data_candidate(case_indices=[0, 1], rules=proposal['rules'])
    assert result['ok'] and result['reference_computed'] is False
    saved = json.loads(tools._path(result['candidate_path']).read_text())
    assert saved['rules'][0]['source'] == source
    assert 'source_artifact' not in saved['rules'][0]
    before = len(engine.archive.of('experimental_case_start'))
    replay = experiments.measure_data_candidate(result['candidate_path'], [0, 1])
    assert result['cases'] == replay['cases']
    assert len(engine.archive.of('experimental_case_start')) == before
    tools._write('generator.py', source + '\n# changed later\n')
    assert json.loads(tools._path(result['candidate_path']).read_text()) == saved


def test_rules_and_candidate_path_are_not_silently_prioritized(tmp_path):
    engine, tools, proposal, context = fixture(tmp_path)
    with pytest.raises(ValueError, match='exactly one'):
        TaskExperiments(engine, tools, context).measure_data_candidate(
            'candidate.json', [0], rules=proposal['rules'])


def test_inspection_exposes_measured_case_identity_without_dense_matrices(tmp_path):
    from cef.workflow_tools import inspect_cases
    cases = [dict(id='one', training_group='supplement', seed=2025, generator_seed=41,
                  reference=3., instance=dict(distance_matrix=[[0, 1], [1, 0]]))]
    records = [dict(instance_id='one', candidate_id='old', fitness=.2, objective=3.006,
                    valid=True, observation_id='obs', config_hash='epoch', trace=[{'solution':[0,1]}])]
    materials = {k:dict(type='json', value=v) for k,v in {
        'training_cases.json':cases, 'training_records.json':records,
        'data_observations.json':dict(cases=[dict(instance_id='one', geometry={'span':[1,1]})])}.items()}
    before = copy.deepcopy(materials)
    result = inspect_cases(materials, instance_ids=['one'])
    assert result['cases'][0]['n_cities'] == 2
    assert result['cases'][0]['observations'][0]['gap_pct'] == .2
    assert result['cases'][0]['observations'][0]['evaluation_hash'] == 'epoch'
    assert 'distance_matrix' not in json.dumps(result) and 'trace' not in json.dumps(result)
    assert materials == before
    with pytest.raises(ValueError, match='unknown'):
        inspect_cases(materials, instance_ids=['missing'])


def test_result_compaction_keeps_raw_evidence_and_failures(tmp_path):
    from cef.workflow_tools import tool_observation
    tools = TaskTools(tmp_path, {}, lambda p:dict(accepted=False), runtime_v2=True)
    raw = dict(ok=False, error='real failed execution', cases=[dict(id='x', solution=list(range(1000)))],
               report={'cases':[{'id':'x','solution':list(range(1000))}]})
    short = tool_observation(tools, 'compare_sources', raw)
    assert short['ok'] is False and short['error'] == raw['error']
    assert len(json.dumps(short)) < len(json.dumps(raw))
    kind, text = tools._material(short['full_result_artifact'])
    assert json.loads(text) == raw


@pytest.mark.parametrize('edits', [[None, None], ['A', 'B'], [{}, {}], [{'edit_id':'A'}, {'edit_id':'B'}]])
def test_bad_edit_structure_is_returned_to_agent_as_rejection(tmp_path, edits):
    from cef.workflow_tools import enable_workflow_tools
    engine, package, source_id = algorithm_fixture(tmp_path)
    tools = TaskTools(tmp_path/'bad', {}, lambda p:dict(accepted=False), runtime_v2=True)
    enable_workflow_tools(engine, tools, 'planner')
    package['edits'] = edits
    result = tools.dispatch('submit_solver_candidate', dict(parent_id='warm_start', source_id=source_id, package=package))
    assert result['accepted'] is False and 'error' in result


def test_generic_submission_cannot_bypass_complete_package_identity(tmp_path):
    from cef.workflow_tools import solver_decision
    from cef.tool_agents import validate_algorithm_submission
    engine, package, source_id = algorithm_fixture(tmp_path)
    decision = solver_decision(engine, 'warm_start', source_id, package)
    decision['candidate_source_id'] = 'source:' + engine.candidates()['warm_start']['source_hash']
    with pytest.raises(ValueError, match='source'):
        validate_algorithm_submission(engine, 'planner', {}, decision)
    decision['candidate_source_id'] = source_id
    del decision['prepared_package']['package_id']
    with pytest.raises(ValueError, match='package_id'):
        validate_algorithm_submission(engine, 'planner', {}, decision)


def test_native_accepted_submission_restores_and_resumes_without_model_call(tmp_path):
    engine, package, source_id = algorithm_fixture(tmp_path)
    root = engine.archive.root/'agent_tasks/step_restore_planner'
    model = NativeFake([('submit_solver_candidate',dict(parent_id='warm_start',source_id=source_id,package=package))])
    value = run_algorithm_task(engine,model,'planner',engine.state(),'step_restore:planner')
    session_path=root/'session/facts.jsonl'
    events=[json.loads(s) for s in session_path.read_text(encoding='utf-8').splitlines()]
    done=next(e['data']['result'] for e in events if e['kind']=='tool_completed')
    target=root/'workspace'/done['receipt']['path'];target.unlink()
    resumed=run_algorithm_task(engine,NativeFake([]),'planner',engine.state(),'step_restore:planner')
    assert resumed==value
    assert json.loads(target.read_text(encoding='utf-8'))==value


def test_inline_data_proposal_restores_from_immutable_tool_receipt(tmp_path):
    from cef.store import canonical
    engine, tools, proposal, context = fixture(tmp_path)
    engine.config.update(exploration_efficiency_v1=True,data_discrimination_v1=True)
    parent=engine.candidates()['warm_start']['source_hash']
    witness=engine.archive.source(engine.archive.read_source(parent)+'\n# witness\n')
    context['payload']['comparison_sources']=[parent,witness]
    exp=TaskExperiments(engine,tools,context)
    result=exp.measure_data_candidate(case_indices=[0],rules=proposal['rules'])
    saved=tools._path(result['candidate_path']);original=saved.read_text(encoding='utf-8');saved.unlink()
    call=dict(type='function',id='measurement',function=dict(name='measure_data_candidate',arguments=json.dumps(dict(rules=proposal['rules'],case_indices=[0]))))
    tools.restore_completed_writes([dict(kind='tool_completed',data=dict(call_id='measurement',call=call,result=result))])
    assert saved.read_text(encoding='utf-8')==original
    assert canonical(json.loads(original))==original
