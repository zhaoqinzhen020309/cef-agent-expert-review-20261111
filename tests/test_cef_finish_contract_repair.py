import copy

import pytest

from cef.research_policy import DEFAULT_SOURCE, DATA_SOURCE, ResearchProgram, ProgramStore
from cef.store import Archive


@pytest.mark.parametrize('label',['revise',{'action':'revise'},None])
def test_builtin_finish_reads_flat_validated_submission_not_optional_decision_label(label):
    submission=dict(action='revise',decision=label,candidate_source_id='source:actual',
                    issue='measured change',open_questions=['unresolved'])
    before=copy.deepcopy(submission)
    handoff=ResearchProgram(DEFAULT_SOURCE).finish('planner',submission,[])
    assert handoff['candidate_source_id']=='source:actual'
    assert handoff['issue']=='measured change'
    assert handoff['open_questions']==['unresolved']
    assert submission==before


def test_existing_builtin_registry_is_versioned_forward_but_custom_strategy_is_not(tmp_path):
    from cef.research_policy import LEGACY_DEFAULT_SOURCE
    a=Archive(tmp_path/'builtin')
    old=a.source(LEGACY_DEFAULT_SOURCE)
    a.add('scope',dict(kind='algorithm'))
    a.add('activated',dict(source_hash=old,reason='initial existing workflow'))
    store=ProgramStore(tmp_path/'builtin')
    assert store.current()!=old
    assert store.archive.read_source(old)==LEGACY_DEFAULT_SOURCE
    assert store.archive.of('builtin_contract_repaired')
    custom=DEFAULT_SOURCE.replace('"previous_research": history','"custom": history')
    other=Archive(tmp_path/'custom'); h=other.source(custom)
    other.add('scope',dict(kind='algorithm'));other.add('activated',dict(source_hash=h))
    assert ProgramStore(tmp_path/'custom').current()==h


def test_builtin_editor_and_data_finish_do_not_unwrap_decision_labels():
    for kind,source,role in [('algorithm',DEFAULT_SOURCE,'editor'),('data',DATA_SOURCE,'data_designer')]:
        value=dict(decision='ready',issue='real package')
        assert ResearchProgram(source,kind=kind).finish(role,value,[])['issue']=='real package'


def test_repaired_current_epoch_uses_new_hook_for_next_role_without_rewriting_old_binding(tmp_path):
    import json
    from types import SimpleNamespace
    from cef.research_policy import LEGACY_DEFAULT_SOURCE,bind_program
    from cef.patch import digest
    archive=Archive(tmp_path/'search')
    old=dict(epoch=1,source_hash=digest(LEGACY_DEFAULT_SOURCE),source=LEGACY_DEFAULT_SOURCE)
    archive.add('research_program_bound',old)
    root=tmp_path/'planner';root.mkdir()
    (root/'research_program.json').write_text(json.dumps(old))
    archive.add('research_program_repair',dict(epoch=1,kind='algorithm',source_hash=digest(DEFAULT_SOURCE),source=DEFAULT_SOURCE))
    engine=SimpleNamespace(archive=archive,config={},training_epoch=1)
    editor=tmp_path/'editor';editor.mkdir()
    assert bind_program(engine,editor).source==DEFAULT_SOURCE
    assert json.loads((root/'research_program.json').read_text())==old


def test_native_accepted_submission_finishes_hook_and_hands_off_to_editor(tmp_path):
    import json
    from cef.alternating import AlternatingEngine
    from cef.tool_agents import _run
    from test_cef_integrated import small_fixture
    from test_cef_tool_agents import NativeFake
    from cef.patch import digest
    c,_=small_fixture(tmp_path,rounds=1)
    c.update(research_policy_source=dict(source=DEFAULT_SOURCE,source_hash=digest(DEFAULT_SOURCE)),
             agent_task_runtime_v2=True,agent_tool_loop_v1=True)
    engine=AlternatingEngine(c,None)
    value=dict(action='revise',decision='revise',candidate_source_id='source:saved',issue='actual proposal')
    model=NativeFake([('submit_candidate',dict(content=json.dumps(value)))])
    assert _run(engine,model,'planner',{},tmp_path/'planner',{},lambda p:dict(accepted=True,value=value),{})==value
    history=engine.archive.of('research_program_task_complete')
    assert history[0]['handoff']['candidate_source_id']=='source:saved'
    editor=NativeFake([('submit_candidate',dict(content='{}'))])
    _run(engine,editor,'editor',{},tmp_path/'editor',{},lambda p:dict(accepted=True,value=dict(decision='ready',issue='package')), {})
    assert len(engine.archive.of('research_program_task_complete'))==2
    context=json.loads((tmp_path/'editor/research_program_context.json').read_text())
    assert context['context']['previous_research'][0]['handoff']['candidate_source_id']=='source:saved'
