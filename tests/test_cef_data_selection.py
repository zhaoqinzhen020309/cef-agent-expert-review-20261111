import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from cef.stable_selection import StableSelector, relative_score
from cef.paired_data import paired_summary
from cef.research_policy import ProgramStore, DATA_SOURCE, ResearchProgram
from cef.store import Archive
from cef.engine import Engine
from test_cef_rsi import tiny_task


def test_selection_metric_is_fixed_baseline_relative_length_not_optimal_gap():
    assert relative_score([9,22],[10,20])==pytest.approx(0)
    assert relative_score([9],[10])==pytest.approx(-10)


def test_paired_data_reports_both_directions_and_does_not_invent_reference():
    rows=[dict(id='x',objectives={'a':10,'b':12}),dict(id='y',objectives={'a':12,'b':10})]
    report=paired_summary(rows,['a','b'])
    assert report['valid'] and report['directions']==2
    assert report['a_better']==1 and report['b_better']==1
    assert 'mean_gap_pct' not in report
    assert paired_summary([dict(id='z',objectives={'a':None,'b':1})],['a','b'])['valid'] is False


def selection_spec():
    matrix=[[0,1,1.414,1],[1,0,1,1.414],[1.414,1,0,1],[1,1.414,1,0]]
    return dict(protocol='synthetic_stable_selection_v1',instances=[dict(id='fixed',split='selection',
        instance=dict(distance_matrix=[[3*x for x in r] for r in matrix]))],
        baseline_source='def solve(instance,time_limit_s,seed):\n    return {"solution":[0,2,1,3]}\n',seed=777)


def test_stable_selection_changes_actual_best_despite_training_order(tmp_path):
    task=tiny_task(tmp_path);c=task['config'];c.update(run_dir=str(tmp_path/'search'),stable_selection=selection_spec())
    engine=Engine(c,None)
    engine.register('old',c['stable_selection']['baseline_source'])
    engine.register('new','def solve(instance,time_limit_s,seed):\n    return {"solution":[0,1,2,3]}\n')
    for cid,fitness in [('old',0),('new',1)]:
        engine.archive.add('measurement',dict(candidate_id=cid,measurement_id=cid,valid=True,fitness=fitness))
    engine.selector.observe('old');engine.selector.observe('new')
    assert engine.best()['candidate_id']=='new'
    assert engine.best()['fitness']==1
    charges=len(engine.archive.of('charge'))
    engine.selector.observe('new')
    assert len(engine.archive.of('charge'))==charges


def test_data_program_has_separate_executable_rank_and_registry(tmp_path):
    alg=ProgramStore(tmp_path/'algorithm')
    data=ProgramStore(tmp_path/'data',kind='data')
    assert alg.current()!=data.current()
    program=data.load()
    assert program.rank_data(dict(valid=True,directions=2,mean_abs_log_ratio=.1),[]) > program.rank_data(dict(valid=True,directions=1,mean_abs_log_ratio=.2),[])
    assert program.kind=='data'


def test_paired_probe_runs_real_solvers_without_reference_backend(tmp_path):
    import json
    from unittest.mock import patch
    from test_cef_measured_loop import fixture
    from cef.task_experiments import TaskExperiments
    engine,tools,proposal,context=fixture(tmp_path)
    engine.config['data_discrimination_v1']=True
    parent=engine.candidates()['warm_start']['source_hash']
    witness=engine.archive.source('def solve(instance,time_limit_s,seed):\n    p=list(range(len(instance["distance_matrix"])))\n    p[1],p[2]=p[2],p[1]\n    return {"solution":p}\n')
    context['payload']['comparison_sources']=[parent,witness]
    with patch('cef.integrated_data.IntegratedDataProvider.prepare_case',side_effect=AssertionError('probe must not request references')):
        result=TaskExperiments(engine,tools,context).measure_data_candidate('candidate.json',[0,1])
    assert result['ok'] and result['reference_computed'] is False
    assert len(result['report']['cases'])==2
    assert len(engine.archive.of('experimental_case_start'))==4
    count=len(engine.archive.of('experimental_case_start'))
    TaskExperiments(engine,tools,context).measure_data_candidate('candidate.json',[0,1])
    assert len(engine.archive.of('experimental_case_start'))==count


def test_seed_reversal_is_not_misreported_as_two_structural_directions():
    r=paired_summary([dict(id='same',objectives={'a':10,'b':11}),
        dict(id='same',objectives={'a':11,'b':10})],['a','b'])
    assert r['unstable_instances']==1 and r['directions']==0


def test_cross_epoch_parent_and_export_follow_selection(tmp_path):
    from unittest.mock import patch
    from cef.alternating import AlternatingEngine
    from test_cef_alternating import AlgorithmFake
    from test_cef_integrated import small_fixture
    from cef.reporting import verify_export
    c,_=small_fixture(tmp_path,rounds=2)
    c.update(stable_selection=selection_spec(),measured_research_loop_v1=True)
    provider=lambda engine,number,parent:c['data_manifest']
    engine=AlternatingEngine(c,AlgorithmFake(),provider)
    output=engine.run()
    assert output['status']=='finished',output['reason']
    assert len(engine.archive.of('round_complete'))==2
    assert all(r['winner']['selection_metric']=='mean_relative_length_to_fixed_baseline_pct' for r in engine.archive.of('round_complete'))
    verify_export(c['run_dir'])


class DataNative:
    def __init__(self,config,archive,ledger):self.config=config;self.archive=archive;self.ledger=ledger;self.turn=0
    def exchange(self,messages,tools,role):
        import json
        from test_cef_tool_agents import call
        self.ledger.charge('llm_tokens',50,usage_known=True);self.turn+=1
        if role=='data_designer':
            return call('submit_candidate',dict(content=json.dumps(dict(action='keep_current',reason='paired evidence retained',evidence_ids=[]))),self.turn)
        if role=='data_research_improver':
            if self.turn==1:
                source=DATA_SOURCE.replace('report["directions"], report["mean_abs_log_ratio"]','report["mean_abs_log_ratio"], report["directions"]')
                return call('write_file',dict(relative_path='program.py',content=source),self.turn)
            return call('submit_candidate',dict(content=json.dumps(dict(source_path='program.py',reason='test alternate executable data ranking',evidence_ids=[]))),self.turn)
        assert role=='planner'
        parent=next(r for r in reversed(self.archive.of('candidate')) if r['candidate_id']=='warm_start')
        package=dict(package_id='pab',parent_id='warm_start',parent_hash=parent['source_hash'],issue='test full candidate',
            evidence_ids=[],joint_reason='joint',edits=[
                dict(edit_id='A',purpose='marker',prediction='valid',exact_replacements=[dict(old='import time',new='import time\n#A')]),
                dict(edit_id='B',purpose='marker',prediction='valid',exact_replacements=[dict(old='def solve',new='#B\ndef solve')])])
        return call('submit_candidate',dict(content=json.dumps(dict(action='revise',edit_count=2,parent_or_target_id='warm_start',
            issue='test',evidence_ids=[],previous_event_update=[],proposed_intents=['A','B'],expected_observations=[],resource_request={},prepared_package=package))),self.turn)


def test_data_scope_rsi_executes_real_data_agent_and_algorithm_generation(tmp_path):
    from test_cef_integrated import small_fixture
    from cef.rsi import make_data_task,evolve
    c,settings=small_fixture(tmp_path,rounds=1)
    c.update(agent_task_runtime_v2=True,agent_tool_loop_v1=True,measured_research_loop_v1=True,
        exploration_efficiency_v1=True,tool_max_turns=None,alternating_data_config=dict(settings,agent_tool_loop_v1=True))
    parent=Path(c['warm_start_source']).read_text()
    # A syntactically distinct, valid witness; reflected tour has the same cost.
    witness=parent+'\n# fixed independent witness\n'
    matrix=[[0,2,2],[2,0,2],[2,2,0]]
    dev=dict(protocol='rsi_synthetic_development_v1',instances=[dict(id='private_dev',split='validation',instance=dict(distance_matrix=matrix,reference=6))])
    task=make_data_task(c,parent,witness,dev)
    store=ProgramStore(tmp_path/'data_programs',kind='data')
    result=evolve(store,[task],tmp_path/'e',1,model_factory=DataNative)
    assert len(result['updates'])==1
    record=result['updates'][0]
    assert record['baseline'][0]['valid'] and record['challenger'][0]['valid']
    traces=list((tmp_path/'e'/'episodes').glob('*/search/agent_tasks/step_0_planner/session/facts.jsonl'))
    assert len(traces)==2
    assert any('data_designer' in p.read_text(encoding='utf-8') for p in (tmp_path/'e').rglob('facts.jsonl'))


@pytest.mark.parametrize('invalid_pair',[False,True])
def test_data_policy_changes_real_adoption_not_just_saved_metadata(invalid_pair):
    import tempfile,json
    from test_cef_integrated import small_fixture
    from test_cef_tool_agents import NativeFake
    from cef.alternating import AlternatingEngine
    from cef.integrated_data import IntegratedDataProvider
    from cef.patch import digest
    from unittest.mock import patch
    from cef.paired_data import measure_rules
    circle='''import math,random
def generate(n_cities,seed,parameters):
    rng=random.Random(seed)
    radius=.2+.1*rng.random()
    offset=rng.random()*6.28
    return [[.5+radius*math.cos(offset+2*math.pi*i/n_cities),.5+radius*math.sin(offset+2*math.pi*i/n_cities)] for i in range(n_cities)]
'''
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);c,settings=small_fixture(root,rounds=1)
        policy=DATA_SOURCE.replace('report["directions"], report["mean_abs_log_ratio"]',
            'max(c["n_cities"] for c in report["cases"])')
        c.update(agent_task_runtime_v2=True,agent_tool_loop_v1=True,measured_research_loop_v1=True,
            exploration_efficiency_v1=True,data_discrimination_v1=True,tool_max_turns=None,
            data_policy_source=dict(source=policy,source_hash=digest(policy)))
        engine=AlternatingEngine(c,None)
        source=Path(c['warm_start_source']).read_text()
        engine.register('warm_start',source);engine.register('witness',source+'\n# witness\n')
        engine.measure_current('warm_start','first');engine.measure_current('witness','second')
        proposal=dict(rules=[dict(name='circle',source=circle,parameters={},weight=1,n_cities=8)],reason='new coverage')
        model=NativeFake([('submit_candidate',dict(content=json.dumps(proposal)))])
        provider=IntegratedDataProvider(dict(settings,agent_tool_loop_v1=True),model)
        def measured(*args,**kwargs):
            if invalid_pair and args[1][0].get('n_cities')==8:
                return dict(valid=False,directions=2,mean_abs_log_ratio=100,cases=[dict(n_cities=8)])
            return measure_rules(*args,**kwargs)
        with patch('cef.paired_data.measure_rules',side_effect=measured):
            selected=provider(engine,1,engine.candidates()['warm_start'])
        result=engine.archive.of('data_round_complete')[-1]
        assert result['selection']['selected']==('old' if invalid_pair else 'new')
        assert result['selection']['paired_rank_new']==(None if invalid_pair else [8])
        assert result['selection']['paired_rank_old']==[7]
        if not invalid_pair:
            assert result['selection']['new_mean_gap_pct']<result['selection']['old_mean_gap_pct']
            assert all(row['n_cities']==8 for row in selected['train'] if row.get('training_group')=='supplement')


def test_selection_and_meta_development_cannot_overlap(tmp_path):
    from cef.rsi import make_task
    t=tiny_task(tmp_path);c=t['config'];c['stable_selection']=selection_spec()
    row=c['stable_selection']['instances'][0]
    dev=dict(protocol='rsi_synthetic_development_v1',instances=[dict(row,split='validation',
        instance=dict(row['instance'],reference=12))])
    with pytest.raises(ValueError,match='duplicates'):
        make_task(c,t['parent_source'],dev)


def test_data_program_selects_actual_historical_witness(tmp_path):
    from cef.paired_data import comparison_sources
    task=tiny_task(tmp_path);engine=Engine(task['config'],None)
    for cid in ('parent','first','second'):
        engine.register(cid,task['parent_source']+'\n#'+cid+'\n')
        engine.archive.add('measurement',dict(candidate_id=cid,measurement_id=cid,valid=True,fitness=0))
    source=DATA_SOURCE+'\ndef select_sources(current_source,candidates,history):\n    return [current_source,candidates[0]["source_hash"]]\n'
    chosen=comparison_sources(engine,engine.candidates()['parent'],ResearchProgram(source,kind='data'))
    assert chosen[1]==engine.candidates()['first']['source_hash']


def test_private_evaluation_is_protected_before_every_epoch_not_only_final(tmp_path):
    from test_cef_integrated import small_fixture
    from cef.alternating import AlternatingEngine
    from cef.patch import digest
    from cef.store import canonical
    c,_=small_fixture(tmp_path,rounds=2)
    engine=AlternatingEngine(c,None,lambda e,n,p:c['data_manifest'])
    engine.register('warm_start',Path(c['warm_start_source']).read_text())
    private=engine.adapter.solver_input(engine.adapter.load(c['data_manifest']['train'][-1]))
    engine._private_eval_hashes={digest(canonical(private))}
    with pytest.raises(ValueError,match='private evaluation'):
        engine.prepare_round()
    assert not engine.archive.of('model_start')
    assert not engine.archive.of('execution_start')


def test_data_rsi_resumes_missing_witness_after_parent_initialization(tmp_path):
    from unittest.mock import patch
    from test_cef_integrated import small_fixture
    from cef.rsi import make_data_task,run_episode
    c,settings=small_fixture(tmp_path,rounds=1)
    c.update(agent_task_runtime_v2=True,agent_tool_loop_v1=True,measured_research_loop_v1=True,
        exploration_efficiency_v1=True,tool_max_turns=None,alternating_data_config=dict(settings,agent_tool_loop_v1=True))
    parent=Path(c['warm_start_source']).read_text()
    dev=dict(protocol='rsi_synthetic_development_v1',instances=[dict(id='dev',split='validation',
        instance=dict(distance_matrix=[[0,2,2],[2,0,2],[2,2,0]],reference=6))])
    task=make_data_task(c,parent,parent+'\n#witness\n',dev)
    program=ResearchProgram(DATA_SOURCE,kind='data');real=Engine.evaluate
    def interrupt(engine,variants,reservation,measure_id):
        value=real(engine,variants,reservation,measure_id)
        if measure_id=='rsi_initial':raise KeyboardInterrupt('after parent before witness')
        return value
    with patch.object(Engine,'evaluate',interrupt):
        with pytest.raises(KeyboardInterrupt):run_episode(task,program,tmp_path/'episode',DataNative)
    result=run_episode(task,program,tmp_path/'episode',DataNative)
    assert result['valid']
    journal=Archive(tmp_path/'episode'/'search')
    assert any(m['measurement_id']=='rsi_anchor:P' for m in journal.of('measurement'))
    assert any(r['role']=='data_designer' for r in journal.of('agent_task_complete'))
