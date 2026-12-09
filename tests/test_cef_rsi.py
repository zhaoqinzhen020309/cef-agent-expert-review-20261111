"""RSI must alter executable research and grade resulting solvers, not its prose."""
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from cef.research_policy import ResearchProgram, ProgramStore, bind_program
from cef.rsi import select_program, validate_development
from cef.store import Archive


PROGRAM = '''def prepare_task(role, payload, materials, history):
    return {"materials": {"selected_history.json": {"type":"json", "value":history[-1:]}},
            "context": {"investigation": "compare measured candidate first"}}

def plan_experiments(request, history):
    return [{"tool":"run_solver_experiment", "arguments":request}]

def finish_task(role, submission, history):
    return {"candidate_source_id": submission.get("candidate_source_id"), "next_question":"check scaling"}
'''


def test_executable_program_changes_context_and_calls_real_dispatch(tmp_path):
    program=ResearchProgram(PROGRAM)
    view=program.prepare('planner',{}, {}, [dict(question='old'),dict(question='new')])
    assert view['context']['investigation']=='compare measured candidate first'
    assert view['materials']['selected_history.json']['value']==[dict(question='new')]
    actual=[]
    result=program.execute_plan(dict(source_id='parent.py'),[],
        lambda name,args: actual.append((name,args)) or dict(ok=True,objective=12))
    assert actual==[('run_solver_experiment',dict(source_id='parent.py'))]
    assert result['executions'][0]['result']['objective']==12
    assert program.finish('planner',dict(candidate_source_id='source:abc'),[])['next_question']=='check scaling'


def test_selected_program_is_bound_at_round_boundary_and_resume_is_pinned(tmp_path):
    store=ProgramStore(tmp_path/'programs')
    first=store.current()
    engine=SimpleNamespace(config=dict(research_policy_registry=str(store.archive.root)),
        archive=Archive(tmp_path/'search'),training_epoch=1)
    a=bind_program(engine, tmp_path/'task1')
    challenger=store.propose(PROGRAM,first,'observed repeated work')
    store.activate(challenger,dict(accepted=True,comparison_id='measured-pair'))
    assert bind_program(engine,tmp_path/'task2').source_hash==a.source_hash
    engine.training_epoch=2
    assert bind_program(engine,tmp_path/'task3').source_hash==challenger
    assert bind_program(engine,tmp_path/'task1').source_hash==a.source_hash


def test_invalid_candidate_cannot_silently_become_incumbent(tmp_path):
    store=ProgramStore(tmp_path)
    before=store.current()
    with pytest.raises((SyntaxError,ValueError)):
        store.propose('def prepare_task(',before,'invalid')
    assert store.current()==before


def episode(score,tokens=100,cases=10,unknown=0):
    return dict(valid=True,mean_gap_pct=score,known_tokens=tokens,case_runs=cases,
        analysis_seconds=0,unknown_requests=unknown,completed_iterations=1,task_id='same')


def test_selection_uses_solver_quality_and_actual_resources_without_weights():
    assert select_program([episode(1)], [episode(.5)])['accepted']
    assert select_program([episode(1)], [episode(1,90)])['accepted']
    assert not select_program([episode(1)], [episode(.5,200)])['accepted']
    assert not select_program([episode(1)], [episode(.5,unknown=1)])['accepted']
    assert not select_program([episode(1)], [dict(episode(.5),valid=False)])['accepted']
    assert not select_program([episode(1)], [dict(episode(.5),analysis_seconds=20)])['accepted']
    with pytest.raises(ValueError):
        select_program([episode(1)], [dict(episode(.5),task_id='different')])


def test_development_is_separate_from_train_and_tsplib(tmp_path):
    row=dict(id='x',split='validation',instance=dict(distance_matrix=[[0,1,2],[1,0,1],[2,1,0]],reference=4))
    validate_development(dict(protocol='rsi_synthetic_development_v1',instances=[row]),[])
    with pytest.raises(ValueError):
        validate_development(dict(protocol='tsplib_original_distance_v1',instances=[row]),[])
    with pytest.raises(ValueError):
        validate_development(dict(protocol='rsi_synthetic_development_v1',instances=[row]),[dict(row,split='train')])


def test_native_task_runs_program_plan_and_next_role_receives_handoff(tmp_path):
    from cef.tool_agents import _run,binding
    from cef.alternating import AlternatingEngine
    from test_cef_integrated import small_fixture
    from test_cef_tool_agents import NativeFake
    c,_=small_fixture(tmp_path,rounds=1)
    c.update(research_policy_source=dict(source=PROGRAM,source_hash=ResearchProgram(PROGRAM).source_hash),
        agent_task_runtime_v2=True,agent_tool_loop_v1=True,exploration_efficiency_v1=True)
    engine=AlternatingEngine(c,None)
    model=NativeFake([('run_research_plan',dict(request=dict(source_id='parent.py'))),
        ('submit_candidate',dict(content='{}'))])
    from unittest.mock import patch
    with patch('cef.task_experiments.TaskExperiments.run',return_value=dict(ok=True,objective=17)) as actual:
        result=_run(engine,model,'planner',{},tmp_path/'native',{'parent.py':binding('source')},
            lambda path:dict(accepted=True,value={}),{})
    assert result=={}
    assert actual.call_args.kwargs==dict(source_id='parent.py')
    assert engine.archive.of('research_program_plan')[0]['result']['executions'][0]['result']['objective']==17
    assert engine.archive.of('research_program_task_complete')[0]['handoff']['next_question']=='check scaling'
    assert json_message(model.messages[0])['task']['research_program']['context']['investigation']
    following=NativeFake([('submit_candidate',dict(content='{}'))])
    _run(engine,following,'editor',{},tmp_path/'following',{},
        lambda path:dict(accepted=True,value={}),{})
    bound=__import__('json').loads((tmp_path/'following'/'bound_materials.json').read_text(encoding='utf-8'))
    assert bound['selected_history.json']['value'][0]['handoff']['next_question']=='check scaling'


def json_message(messages):
    import json
    return json.loads(messages[1]['content'])


class MeteredNative:
    """Deterministic API replacement; workers, patches, scoring and selection remain real."""
    calls=0
    def __init__(self,config,archive,ledger):
        self.config=config;self.archive=archive;self.ledger=ledger;self.turns={}

    def exchange(self,messages,tools,role):
        import json
        from cef.research_policy import DEFAULT_SOURCE
        from test_cef_tool_agents import call
        MeteredNative.calls+=1
        level=json_message(messages)['task'].get('research_program',{}).get('context',{}).get('level',0)
        self.ledger.charge('llm_tokens',max(1,100-level*10),usage_known=True)
        turn=self.turns.get(role,0);self.turns[role]=turn+1
        assert turn<5,'fixture response rejected; inspect the real validation error'
        if role=='research_improver':
            if turn==0:
                source=DEFAULT_SOURCE.replace('"previous_research": history',f'"previous_research": history, "level": {level+1}')
                return call('write_file',dict(relative_path='next_program.py',content=source),MeteredNative.calls)
            return call('submit_candidate',dict(content=json.dumps(dict(source_path='next_program.py',
                reason='test executable context and reuse',evidence_ids=['program_comparisons.json']))),MeteredNative.calls)
        assert role=='planner'
        if turn==0 and level==0:
            return call('run_research_plan',dict(request=dict(jobs=[dict(tool='run_solver_experiment',
                arguments=dict(source_id='parent.py',instance_ids=['train']))])),MeteredNative.calls)
        parent=self.archive.of('candidate')[0]
        source=self.archive.read_source(parent['source_hash'])
        package=dict(package_id='real_package',parent_id=parent['candidate_id'],parent_hash=parent['source_hash'],
            issue='improve permutation',evidence_ids=[],joint_reason='complete candidate',edits=[
                dict(edit_id='A',purpose='improve order',prediction='shorter tour',exact_replacements=[
                    dict(old='[0,2,1,3]',new='[0,1,2,3]')]),
                dict(edit_id='B',purpose='document candidate',prediction='unchanged legality',exact_replacements=[
                    dict(old='def solve',new='# measured complete candidate\ndef solve')])])
        decision=dict(action='revise',parent_or_target_id=parent['candidate_id'],edit_count=2,
            issue='test complete generation',proposed_intents=['order','document'],evidence_ids=[],
            previous_event_update=[],expected_observations=[],resource_request={},prepared_package=package)
        return call('submit_candidate',dict(content=json.dumps(decision)),MeteredNative.calls)


def tiny_task(tmp_path):
    from test_cef_iterations_billing import iteration_config
    from cef.rsi import make_task
    matrix=[[0,1,1.41421356237,1],[1,0,1,1.41421356237],[1.41421356237,1,0,1],[1,1.41421356237,1,0]]
    c=iteration_config(str(tmp_path/'search'),1)
    c.update(task='tsp',agent_task_runtime_v2=True,agent_tool_loop_v1=True,
        exploration_efficiency_v1=True,common_start_probe=False,solver_time_limit_s=.2,
        evaluation_workers=1,console_progress=False,tool_max_turns=None,tool_timeout_s=10)
    c['data_manifest']=dict(train=[dict(id='train',split='train',instance=dict(distance_matrix=matrix,reference=4))])
    dev=dict(protocol='rsi_synthetic_development_v1',instances=[dict(id='dev',split='validation',
        instance=dict(distance_matrix=[[2*x for x in r] for r in matrix],reference=8))])
    source='def solve(instance,time_limit_s,seed):\n    return {"solution":[0,2,1,3]}\n'
    return make_task(c,source,dev)


def test_two_recursive_updates_generate_real_solvers_select_and_resume(tmp_path):
    from cef.rsi import evolve
    task=tiny_task(tmp_path)
    store=ProgramStore(tmp_path/'programs')
    first=store.current()
    result=evolve(store,[task],tmp_path/'evolution',2,model_factory=MeteredNative)
    assert len(result['updates'])==2
    assert result['updates'][0]['accepted']
    assert store.current()!=first
    assert store.load().prepare('planner',{}, {},[])['context']['level']>=1
    second=result['updates'][1]
    assert store.load(second['candidate_hash']).prepare('research_improver',{}, {},[])['context']['level']==2
    for record in result['updates']:
        assert record['baseline'][0]['mean_gap_pct']==0
        assert record['challenger'][0]['valid']
        assert record['proposal_usage']
    assert result['updates'][0]['baseline'][0]['case_runs']==4
    assert result['updates'][0]['challenger'][0]['case_runs']==3
    # The selected source is actually used by an ordinary task, not just stored.
    from cef.tool_agents import _run
    from cef.engine import Engine
    from test_cef_tool_agents import NativeFake
    c=copy.deepcopy(task['config']);c.update(run_dir=str(tmp_path/'normal_search'),research_policy_registry=str(store.archive.root))
    normal=Engine(c,None);native=NativeFake([('submit_candidate',dict(content='{}'))])
    _run(normal,native,'planner',{},tmp_path/'normal_task',{},lambda p:dict(accepted=True,value={}),{})
    assert json_message(native.messages[0])['task']['research_program']['source_hash']==store.current()
    before=MeteredNative.calls
    assert evolve(store,[task],tmp_path/'evolution',2,model_factory=MeteredNative)==result
    assert MeteredNative.calls==before


def test_legacy_path_cannot_pass_rsi_check(tmp_path):
    from cef.rsi import make_task
    t=tiny_task(tmp_path)
    config=copy.deepcopy(t['config']);config['agent_tool_loop_v1']=False
    with pytest.raises(ValueError,match='native-tool'):
        make_task(config,t['parent_source'],dict(protocol='rsi_synthetic_development_v1',instances=t['development']))


def test_runtime_invalid_program_is_measured_rejected_without_parent_fallback(tmp_path):
    from cef.rsi import run_episode,select_program
    task=tiny_task(tmp_path)
    bad=PROGRAM.replace('return {"materials":','return {"wrong":')
    result=run_episode(task,ResearchProgram(bad),tmp_path/'invalid',MeteredNative)
    assert not result['valid']
    assert result['source_hash'] is None
    assert 'ResearchProgramError' in result['error']
    assert not select_program([dict(result,valid=True,completed_iterations=1,mean_gap_pct=0)], [result])['accepted']


def test_partial_usage_and_development_detail_are_not_hidden_or_forwarded():
    from cef.rsi import public_feedback
    value=[dict(baseline=[dict(mean_gap_pct=1,development_cases=[dict(id='secret')])])]
    assert public_feedback(value)==[dict(baseline=[dict(mean_gap_pct=1)])]


@pytest.mark.parametrize('returned',["{'context': {'bad': {1,2}}}",
    "{'context': {'bad': float('nan')}}", "{'materials': {'bad': {}}}"])
def test_bad_program_serialization_and_materials_are_rejectable(tmp_path,returned):
    from cef.rsi import run_episode
    bad=PROGRAM[:PROGRAM.index('def prepare_task')]+'''def prepare_task(role,payload,materials,history):
    return '''+returned+'\n\n'+PROGRAM[PROGRAM.index('def plan_experiments'):]
    result=run_episode(tiny_task(tmp_path),ResearchProgram(bad),tmp_path/'bad',MeteredNative)
    assert not result['valid']
    assert 'ResearchProgramError' in result['error']


def test_interrupted_development_execution_is_not_silently_repeated(tmp_path):
    from unittest.mock import patch
    from cef.runner import Runner
    from cef.research_policy import DEFAULT_SOURCE
    from cef.rsi import run_episode
    task=tiny_task(tmp_path);program=ResearchProgram(DEFAULT_SOURCE)
    real=Runner.case
    def interrupt(runner,source,adapter,instance,seed,on_started=None,**kwargs):
        if instance.get('reference')==8:
            on_started()
            raise KeyboardInterrupt('between worker start and result persistence')
        return real(runner,source,adapter,instance,seed,on_started,**kwargs)
    with patch.object(Runner,'case',interrupt):
        with pytest.raises(KeyboardInterrupt):run_episode(task,program,tmp_path/'e',MeteredNative)
    before=MeteredNative.calls
    with pytest.raises(RuntimeError,match='outcome unknown'):
        run_episode(task,program,tmp_path/'e',MeteredNative)
    assert MeteredNative.calls==before


def test_bad_runtime_proposal_does_not_block_next_update(tmp_path):
    from cef.rsi import evolve
    from test_cef_tool_agents import call
    class BadFirst(MeteredNative):
        def exchange(self,messages,tools,role):
            if role=='research_improver' and 'update_001' in str(self.archive.root) and not self.turns.get(role):
                self.turns[role]=1
                self.ledger.charge('llm_tokens',10,usage_known=True)
                bad=PROGRAM.replace('return {"materials":','return {"wrong":')
                return call('write_file',dict(relative_path='next_program.py',content=bad),991)
            return super().exchange(messages,tools,role)
    store=ProgramStore(tmp_path/'programs')
    output=evolve(store,[tiny_task(tmp_path)],tmp_path/'e',2,model_factory=BadFirst)
    assert not output['updates'][0]['accepted']
    assert output['updates'][1]['accepted']
    assert len(output['updates'])==2


def test_improver_can_repair_syntax_error_in_same_native_session(tmp_path):
    import json
    from cef.engine import Engine
    from cef.tool_agents import run_research_improver
    from test_cef_tool_agents import NativeFake
    task=tiny_task(tmp_path);store=ProgramStore(tmp_path/'programs')
    c=copy.deepcopy(task['config']);c.update(run_dir=str(tmp_path/'improver'),research_policy_registry=str(store.archive.root))
    engine=Engine(c,None)
    submission=dict(content=json.dumps(dict(source_path='program.py',reason='repair implementation',evidence_ids=[])))
    model=NativeFake([('write_file',dict(relative_path='program.py',content='def prepare_task(')),
        ('submit_candidate',submission),('write_file',dict(relative_path='program.py',content=PROGRAM)),
        ('submit_candidate',submission)])
    result=run_research_improver(engine,model,store,tmp_path/'task',{})
    assert result['source_hash']==ResearchProgram(PROGRAM).source_hash
    session=Archive(tmp_path/'task'/'session')
    outputs=session.of('tool_completed')
    assert outputs[1]['result']['accepted'] is False
    assert 'SyntaxError' in outputs[1]['result']['error']
    assert outputs[3]['result']['accepted'] is True
