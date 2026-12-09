import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cef.patch import digest
from cef.store import Archive
from cef.task_tools import TaskTools
from cef.task_experiments import TaskExperiments


SOURCE = 'def solve(instance,time_limit_s,seed):\n    return {"solution":[0,1,2]}\n'


def tools_fixture(tmp_path):
    archive = Archive(tmp_path/'search')
    tools = TaskTools(tmp_path/'task', {}, lambda p: dict(accepted=True,value=json.loads(p.read_text())), runtime_v2=True)
    engine = SimpleNamespace(archive=archive)
    TaskExperiments(engine, tools)
    return archive, tools


def test_write_python_returns_readable_registered_source_id(tmp_path):
    archive, tools = tools_fixture(tmp_path)
    result = tools.dispatch('write_file',dict(relative_path='candidate.py',content=SOURCE))
    assert result['source_id'] == 'source:'+digest(SOURCE)
    assert archive.read_source(digest(SOURCE)) == SOURCE
    assert tools.dispatch('read_artifact',dict(artifact_id=result['source_id']))['content'] == SOURCE


def test_python_export_registers_source_before_returning_receipt(tmp_path):
    archive, tools = tools_fixture(tmp_path)
    result = tools.dispatch('run_python',dict(code='files={"candidate.py":'+repr(SOURCE)+'}',input_artifact_ids=[]))
    assert result['ok'], result
    saved = result['saved_files'][0]
    assert saved['source_id'] == 'source:'+saved['sha256']
    assert archive.read_source(saved['sha256']) == SOURCE


def test_unknown_source_is_a_tool_rejection_not_infrastructure_exception(tmp_path):
    archive, tools = tools_fixture(tmp_path)
    from cef.tool_agents import validate_algorithm_submission
    engine = SimpleNamespace(archive=archive,research=None,config={},action_context=lambda:None)
    tools.submit = lambda p: validate_algorithm_submission(engine,'planner',{},json.loads(p.read_text()))
    value=dict(candidate_source_id='source:'+'0'*64)
    result = tools.dispatch('submit_candidate',dict(content=json.dumps(value)))
    assert result['accepted'] is False
    assert 'source' in result['error'].lower()
    assert 'infrastructure' not in result['error'].lower()


def test_restoring_completed_old_export_registers_actual_immutable_source(tmp_path):
    archive, tools = tools_fixture(tmp_path)
    tools.source_writer = None
    result = tools.dispatch('run_python',dict(code='files={"candidate.py":'+repr(SOURCE)+'}',input_artifact_ids=[]))
    assert not (archive.root/'sources'/(digest(SOURCE)+'.py')).exists()
    TaskExperiments(SimpleNamespace(archive=archive),tools)
    call=dict(id='call',type='function',function=dict(name='run_python',arguments=json.dumps(dict(code='files={"candidate.py":'+repr(SOURCE)+'}',input_artifact_ids=[]))))
    tools.restore_completed_writes([dict(kind='tool_completed',data=dict(call_id='call',call=call,result=result))])
    assert archive.read_source(digest(SOURCE)) == SOURCE


def test_rejected_source_reference_returns_to_same_agent_loop_for_correction(tmp_path):
    from cef.tool_agents import validate_algorithm_submission
    from cef.tool_session import ToolSession
    from test_cef_tool_agents import NativeFake
    archive, tools = tools_fixture(tmp_path)
    engine = SimpleNamespace(archive=archive,research=None,config={},action_context=lambda:None,
                             known_evidence_ids=lambda:set(),experiences=SimpleNamespace(cards=lambda:[]))
    tools.submit = lambda p: validate_algorithm_submission(engine,'planner',{},json.loads(p.read_text()))
    good=dict(action='inspect',parent_or_target_id='warm_start',evidence_ids=[],previous_event_update=[])
    model=NativeFake([('submit_candidate',dict(content=json.dumps(dict(candidate_source_id='source:'+'0'*64)))),
                      ('submit_candidate',dict(content=json.dumps(good)))])
    session=ToolSession(tools.root,model,tools.schemas,tools.dispatch,role='planner',system='fixture',payload={},runtime_v2=True)
    assert session.run()==good
    assert len(model.messages)==2
    assert session.archive.of('tool_completed')[0]['result']['accepted'] is False
    assert len(session.archive.of('submitted'))==1


def pending_fixture(tmp_path):
    archive, tools = tools_fixture(tmp_path)
    tools.source_writer = None
    args=dict(code='files={"candidate.py":'+repr(SOURCE)+'}',input_artifact_ids=[])
    result=tools.dispatch('run_python',args)
    session=Archive(tools.root/'session')
    session.add('tool_completed',dict(call_id='export',call=dict(function=dict(name='run_python',arguments=json.dumps(args))),result=result))
    value=dict(action='revise',candidate_source_id='source:'+digest(SOURCE))
    arguments=dict(content=json.dumps(value))
    call=dict(id='submit',type='function',function=dict(name='submit_candidate',arguments=json.dumps(arguments)))
    session.add('tool_started',dict(turn=2,call_id='submit',call=call))
    def missing(path):raise FileNotFoundError('source was not registered')
    tools.submit=missing
    with pytest.raises(RuntimeError,match='submission infrastructure'):
        tools.dispatch('submit_candidate',arguments)
    return tools,result,value


def test_pending_handoff_recovery_requires_real_immutable_export_proof(tmp_path):
    from cef.submission_recovery import pending_handoff
    tools,result,value=pending_fixture(tmp_path)
    proof=pending_handoff(tools.root)
    assert proof['source']==SOURCE
    assert proof['value']==value
    assert proof['start']['turn']==2
    artifact=result['saved_files'][0]['artifact_id'].split(':',1)[1]
    (tools.results/artifact).write_text('tampered')
    with pytest.raises(ValueError,match='corrupted'):
        pending_handoff(tools.root)


def test_recovery_will_not_repeat_an_unknown_solver_tool(tmp_path):
    from cef.submission_recovery import pending_handoff
    tools,_,_=pending_fixture(tmp_path)
    session=Archive(tools.root/'session')
    session.records[-1]['data']['call']['function']['name']='run_solver_experiment'
    session.path.write_text(''.join(json.dumps(r)+'\n' for r in session.records))
    with pytest.raises(ValueError,match='effects cannot be repeated'):
        pending_handoff(tools.root)


def test_legacy_restore_preserves_overwritten_source_versions_in_registry(tmp_path):
    archive,tools=tools_fixture(tmp_path)
    tools.source_writer=None
    events=[]
    versions=[SOURCE,SOURCE+'\n# second version\n']
    for i,content in enumerate(versions):
        args=dict(relative_path='candidate.py',content=content)
        result=tools.dispatch('write_file',args)
        events.append(dict(kind='tool_completed',data=dict(call_id=str(i),
            call=dict(function=dict(name='write_file',arguments=json.dumps(args))),result=result)))
    TaskExperiments(SimpleNamespace(archive=archive),tools)
    tools.restore_completed_writes(events)
    assert [archive.read_source(digest(text)) for text in versions]==versions


def test_other_submission_field_errors_also_return_feedback_without_host_rewriting(tmp_path):
    from cef.tool_agents import validate_algorithm_submission
    archive,tools=tools_fixture(tmp_path)
    archive.source(SOURCE)
    engine=SimpleNamespace(archive=archive,research=None,config={},action_context=lambda:None)
    tools.submit=lambda p:validate_algorithm_submission(engine,'planner',{},json.loads(p.read_text()))
    original=dict(action='inspect',parent_or_target_id='warm_start',candidate_source_id='source:'+digest(SOURCE),
                  previous_event_update='an explanation, not a list')
    result=tools.dispatch('submit_candidate',dict(content=json.dumps(original)))
    assert result['accepted'] is False
    assert 'previous_event_update must be a list' in result['error']
    frozen=json.loads(Path(result['receipt']['frozen_path']).read_text())
    assert frozen==original
