import copy
import pytest
from unittest.mock import patch
from cef.measurements import SharedMeasurements
from cef.task_experiments import TaskExperiments
from test_cef_research_progress import setup

SOURCE='def solve(instance,time_limit_s,seed,*,observer=None,initial_solution=None):\n    route=[0,1,2]\n    if observer: observer(route)\n    return {"solution":route}\n'

def test_real_research_and_formal_share_explicit_equal_seed(tmp_path):
    engine,tools,exp=setup(tmp_path)
    engine.workers=1
    tools.artifacts['tiny.py']=dict(type='text',value=SOURCE)
    instance=dict(tools.artifacts['training_cases.json']['value'][0]['instance'],reference=4.)
    first=exp.run('tiny.py',instance_ids=['a'],solver_seed=2025)
    assert first['conditions']['matched_formal_execution']
    shared=engine.shared_measurements
    record,reused=shared.execute_case(engine,SOURCE,instance,2025,active_parallel_cases=1)
    assert reused and record['valid']
    assert record['observation_id']==first['cases'][0]['observation_id']
    assert len(shared.archive.of('observation_start'))==1


def test_repeat_is_independent_and_invalid_first_remains_primary(tmp_path):
    store=SharedMeasurements(tmp_path)
    first,reused=store.obtain('k',{},lambda:dict(valid=False,error='invalid'))
    repeat,reused=store.obtain('k',{},lambda:dict(valid=True,objective=1),observation_mode='repeat')
    assert not reused and repeat['valid']
    primary,reused=store.obtain('k',{},lambda:pytest.fail('must reuse first invalid'))
    assert reused and not primary['valid']
    assert len(store.archive.of('observation'))==2


def test_unknown_execution_blocks_even_explicit_repeat(tmp_path):
    store=SharedMeasurements(tmp_path)
    with pytest.raises(RuntimeError,match='lost'):
        store.obtain('k',{},lambda:(_ for _ in ()).throw(RuntimeError('lost')))
    with pytest.raises(RuntimeError,match='unknown'):
        store.obtain('k',{},lambda:{},observation_mode='repeat')


@pytest.mark.parametrize('change',['seconds','trace','seed','source','parallel','start','reference','memory'])
def test_shared_case_conditions_isolate(change,tmp_path):
    engine,tools,exp=setup(tmp_path)
    instance=dict(tools.artifacts['training_cases.json']['value'][0]['instance'],reference=4.)
    shared=engine.shared_measurements
    args=dict(active_parallel_cases=1,research_request={'kind':'trace','trace_policy':engine.config.get('trace_policy',{})})
    from cef.runner import Runner
    with patch.object(engine.runner,'case',return_value=dict(valid=False,error='invalid')):
        first,_=shared.execute_case(engine,SOURCE,instance,2025,**args)
    source=SOURCE;seed=2025
    if change=='seconds':args['runner']=Runner(engine.runner.limit/2,engine.runner.memory_mb)
    if change=='memory':args['runner']=Runner(engine.runner.limit,engine.runner.memory_mb+1)
    if change=='trace':args['research_request']=None
    if change=='seed':seed=2026
    if change=='source':source+='\n'
    if change=='parallel':args['active_parallel_cases']=2
    if change=='start':args['research_request']=dict(kind='common_start',initial_solution=[0,1,2])
    if change=='reference':instance['reference']=5.
    with patch('cef.runner.Runner.case',return_value=dict(valid=False,error='invalid')):
        second,reused=shared.execute_case(engine,source,instance,seed,**args)
    assert not reused and first['observation_id']!=second['observation_id']


def test_research_progress_persists_without_checkpoint(tmp_path):
    engine,tools,exp=setup(tmp_path)
    with patch.object(tools,'_checkpoint',side_effect=AssertionError('must not compact')):
        result=exp.update_research('why','parent.py','finding',[],'submit',[])
    assert result['ok'] and 'context_checkpoint' not in result
    assert engine.archive.of('research_update')[-1]['next_action']=='submit'

def test_repeated_research_reuses_without_charging_and_repeat_charges_once(tmp_path):
    engine,tools,exp=setup(tmp_path)
    tools.artifacts['tiny.py']=dict(type='text',value=SOURCE)
    first=exp.run('tiny.py',instance_ids=['a'])
    before=engine.ledger.used('analysis_seconds')
    second=exp.run('tiny.py',instance_ids=['a'])
    assert second['cases'][0]['observation_id']==first['cases'][0]['observation_id']
    assert second['cases'][0]['reused_observation']
    assert engine.ledger.used('analysis_seconds')==before
    third=exp.run('tiny.py',instance_ids=['a'],observation_mode='repeat')
    assert third['cases'][0]['observation_id']!=first['cases'][0]['observation_id']
    assert engine.ledger.used('analysis_seconds')>before
    assert len(engine.archive.of('experimental_case_start'))==2


def test_batch_handoff_persists_without_checkpoint(tmp_path):
    engine,tools,exp=setup(tmp_path)
    tools.artifacts['tiny.py']=dict(type='text',value=SOURCE)
    with patch.object(tools,'_checkpoint',side_effect=AssertionError('must not compact')):
        result=exp.run_batch('why',[dict(tool='run_solver_experiment',arguments=dict(source_id='tiny.py',instance_ids=['a']))],handoff='next inspect source')
    assert result['ok'] and 'context_checkpoint' not in result
    assert engine.archive.of('research_batch_progress')[-1]['research_progress']=='next inspect source'

def test_shared_contract_freezes_actual_runtime(tmp_path):
    import sys
    engine,_,_=setup(tmp_path)
    contract=engine.shared_measurements.contract(engine)
    assert contract['runtime']['executable']==sys.executable
    assert contract['runtime']['python']==sys.version

def test_probe_adapter_scores_attached_baseline_without_optimum():
    from cef.task_experiments import ProbeAdapter
    class Adapter:
        def objective(self,instance,solution):return 3.
        def score(self,instance,solution):return 3.,-25.
    assert ProbeAdapter(Adapter()).score({'training_baseline':{'objective':4.}},[0,1,2])==(3.,-25.)

def test_research_keeps_original_reference_gap_separate_from_training_score(tmp_path):
    engine,tools,exp=setup(tmp_path)
    tools.artifacts['training_cases.json']['value'][0]['instance']['training_baseline']={'objective':5.}
    with patch('cef.runner.Runner.case',return_value=dict(valid=True,objective=3.,fitness=-40.,solution=[0,1,2],elapsed=.01)),patch.object(engine.adapter,'score',return_value=(3.,-40.)):
        result=exp.run('parent.py',instance_ids=['a'])
    assert result['cases'][0]['reference_gap_pct']==-25.
    assert result['cases'][0]['training_score']==-40.

def test_shared_fssp_research_observation_keeps_formal_makespan(tmp_path):
    from cef.tasks import TaskAdapter
    engine,tools,exp=setup(tmp_path)
    engine.config['task']='fssp';engine.adapter=TaskAdapter('fssp')
    tools.artifacts['tiny.py']=dict(type='text',value=SOURCE)
    instance={'processing_times':[[1,2],[2,1],[1,1]]}
    tools.artifacts['training_cases.json']['value']=[dict(id='a',seed=2025,instance=instance)]
    research=exp.run('tiny.py',instance_ids=['a'])
    record,reused=engine.shared_measurements.execute_case(engine,SOURCE,instance,2025,active_parallel_cases=1)
    assert reused and record['fitness']==engine.adapter.objective(instance,[0,1,2])

def test_relative_data_measurement_rejects_unsupported_nonpaired_contract(tmp_path):
    from cef.relative_baseline import PROTOCOL
    from test_cef_measured_loop import fixture
    engine,tools,proposal,context=fixture(tmp_path)
    engine.config['training_protocol']=PROTOCOL
    experiments=TaskExperiments(engine,tools,data_context=context)
    with patch('cef.integrated_data.independent_reference',side_effect=AssertionError('SCIP must not run')):
        with pytest.raises(ValueError,match='paired'):
            experiments.measure_data_candidate('candidate.json',[0])


def test_native_relative_paired_data_probes_real_three_scales_without_exact_reference(tmp_path):
    import json
    from cef.relative_baseline import PROTOCOL
    from cef.recipes import normalize_rules,dispatch
    from cef.tasks import TaskAdapter
    from test_cef_measured_loop import fixture
    engine,tools,proposal,context=fixture(tmp_path)
    engine.config.update(training_protocol=PROTOCOL,data_discrimination_v1=True)
    engine.adapter=TaskAdapter('tsp',PROTOCOL)
    original=engine.archive.read_source(context['payload']['calibration_source_hash'])
    other=engine.archive.source(original+'\n')
    context['payload']['comparison_sources']=[context['payload']['calibration_source_hash'],other]
    context['payload']['instance_seeds']=list(range(64))
    proposal['rules']=[dict(proposal['rules'][0],name='scale '+str(n),n_cities=n) for n in (100,500,1000)]
    plan=dispatch(normalize_rules(proposal),context['payload']['instance_seeds'])
    indices=[next(i for i,item in enumerate(plan) if item['n_cities']==n) for n in (100,500,1000)]
    tools._write('candidate.json',json.dumps(proposal))
    experiments=TaskExperiments(engine,tools,data_context=context)
    tools.enable_research(experiments)
    tools.enable_data_measurement(experiments.measure_data_candidate)
    with patch('cef.integrated_data.independent_reference',side_effect=AssertionError('SCIP must not run')):
        result=tools.dispatch('measure_data_candidate',dict(candidate_path='candidate.json',case_indices=indices))
    assert result['ok'],result
    assert result['metric']=='paired_log_length_ratio'
    assert result['reference_computed'] is False
    assert {c['n_cities'] for c in result['cases']}=={100,500,1000}
    assert all(all(v>0 for v in c['objectives'].values()) for c in result['cases'])
    assert all('training_baseline' not in c and 'reference_gap_pct' not in c for c in result['cases'])
    assert 'mean_reference_gap_pct' not in result and 'mean_training_score' not in result
    assert len(engine.shared_measurements.archive.of('observation'))==6
    assert len(engine.archive.of('experimental_case_start'))==6
    before=engine.ledger.used('analysis_seconds')
    repeated=tools.dispatch('measure_data_candidate',dict(candidate_path='candidate.json',case_indices=indices))
    assert repeated['cases']==result['cases']
    assert engine.ledger.used('analysis_seconds')==before
