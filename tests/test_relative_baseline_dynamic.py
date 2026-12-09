import unittest
from cef.tasks import TaskAdapter

class RelativeBaselineTests(unittest.TestCase):
    def test_relative_score_negative_and_hidden_reference(self):
        adapter=TaskAdapter('tsp','relative_baseline_dynamic_v1')
        instance=dict(distance_matrix=[[0,1,1],[1,0,1],[1,1,0]],reference=2,
                      training_baseline=dict(objective=6))
        self.assertEqual(adapter.score(instance,[0,1,2]),(3.,-50.))
        self.assertEqual(set(adapter.solver_input(instance)),{'distance_matrix'})
        self.assertEqual(TaskAdapter('tsp').score(instance,[0,1,2]),(3.,50.))
    def test_missing_baseline_fails_closed(self):
        with self.assertRaisesRegex(ValueError,'baseline'):
            TaskAdapter('tsp','relative_baseline_dynamic_v1').score(dict(distance_matrix=[[0,1,1],[1,0,1],[1,1,0]],reference=3),[0,1,2])
    def test_coverage_uses_dispatched_counts(self):
        from cef.relative_baseline import validate_coverage
        validate_coverage([dict(n_cities=n) for n in [100,500,1000]])
        with self.assertRaisesRegex(ValueError,'coverage'):
            validate_coverage([dict(n_cities=100)])

if __name__=='__main__':unittest.main()
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import pytest
from cef.config import file_hash
from cef.data import receipt
from cef.relative_baseline import prepare_row,PROTOCOL
from cef.measurements import SharedMeasurements
from cef.store import Archive
from cef.tasks import TaskAdapter


def baseline_engine(tmp_path):
    source=tmp_path/'baseline.py';source.write_text('def solve(instance,time_limit_s,seed):\n return {"solution":[0,1,2]}\n')
    config=dict(task='tsp',training_protocol=PROTOCOL,relative_baseline_source=receipt(source),warm_start_receipt=receipt(source),evaluation_seed_manifest={'a':2025},solver_time_limit_s=1,measured_research_loop_v1=True)
    count=[]
    def case(source,adapter,instance,seed,on_started=None,**kwargs):
        count.append(1)
        if on_started:on_started()
        objective,fitness=adapter.score(instance,[0,1,2])
        return dict(valid=True,solution=[0,1,2],objective=objective,fitness=fitness,elapsed=.01)
    engine=SimpleNamespace(config=config,adapter=TaskAdapter('tsp',PROTOCOL),workers=1,research=None,archive=Archive(tmp_path/'search'),runner=SimpleNamespace(case=case,limit=1,memory_mb=1024),ledger=SimpleNamespace(charge=lambda *args,**kwargs:None),shared_measurements=SharedMeasurements(tmp_path/'measurements'))
    row=dict(id='a',split='train',instance=dict(distance_matrix=[[0,1,1],[1,0,1],[1,1,0]],reference=2))
    return engine,row,count


def test_fixed_baseline_recomputed_and_reused(tmp_path):
    engine,row,count=baseline_engine(tmp_path)
    first=prepare_row(engine,row)
    assert first['training_baseline']['objective']==3
    assert first['instance']['reference']==2
    assert prepare_row(engine,first)==first
    assert prepare_row(engine,row)==first
    assert len(count)==1
    assert engine.adapter.score(engine.adapter.load(first),[0,1,2])==(3.,0.)


def test_fixed_baseline_invalid_not_replaced_or_retried(tmp_path):
    engine,row,count=baseline_engine(tmp_path)
    def invalid(*args,**kwargs):
        count.append(1)
        return dict(valid=False,error='illegal permutation',objective=None,solution=[0,0,1])
    engine.runner.case=invalid
    for _ in range(2):
        with pytest.raises(RuntimeError,match='no replacement'):prepare_row(engine,row)
    assert len(count)==1


def test_fixed_baseline_rejects_changed_source_or_conditions(tmp_path):
    engine,row,count=baseline_engine(tmp_path)
    prepared=prepare_row(engine,row)
    engine.config['solver_time_limit_s']=2
    with pytest.raises(ValueError,match='conditions changed'):prepare_row(engine,prepared)


def test_dynamic_case_never_calls_exact_reference(tmp_path):
    from cef.integrated_data import IntegratedDataProvider
    engine,row,count=baseline_engine(tmp_path)
    settings=dict(n_cities=3,generator_seconds=1,reference_gap_pct=.00001)
    item=dict(id='a',instance_seed=2025,rule_version='v',rule_name='small',n_cities=3)
    rule=dict(source='def generate(n_cities,seed,parameters):\n return [[0,0],[1,0],[0,1]]\n',parameters={})
    with patch('cef.integrated_data.generate_coordinates',return_value=[[0,0],[1,0],[0,1]]),patch('cef.integrated_data.independent_reference',side_effect=AssertionError('SCIP must not run')):
        row=IntegratedDataProvider(settings,None).prepare_case(tmp_path,item,rule,settings,engine)
    assert 'reference' not in row
    assert row['training_baseline']['objective']==pytest.approx(2+2**.5)
    assert row['n_cities']==3

def test_terminal_uses_one_common_relative_sample_and_verifies_export_without_runs(tmp_path):
    from test_cef_terminal_selection import fixture
    from cef.terminal_selection import TerminalSelector
    engine,_=fixture(tmp_path)
    h=engine.archive.of('candidate')[0]['source_hash']
    source=engine.archive.root/'sources'/f'{h}.py'
    engine.config.update(training_protocol=PROTOCOL,relative_baseline_source=receipt(source),warm_start_receipt=receipt(source))
    engine.adapter=TaskAdapter('tsp',PROTOCOL)
    engine.shared_measurements=SharedMeasurements(tmp_path/'shared')
    runs=[]
    def case(source,adapter,instance,seed,on_started=None,**kwargs):
        runs.append(1)
        if on_started:on_started()
        objective,fitness=adapter.score(instance,[0,1,2])
        return dict(valid=True,solution=[0,1,2],objective=objective,fitness=fitness,elapsed=.01)
    engine.runner.case=case
    for item in engine.frozen_config['data_manifest']['train']:prepare_row(engine,item,seed=2025)
    import json
    for epoch in engine.archive.of('training_epoch'):
        for item in json.loads(Path(epoch['artifact']['path']).read_text())['data_manifest']['train']:prepare_row(engine,item,seed=2025)
    selector=TerminalSelector(engine)
    result=selector.select()
    assert result['metric']=='mean_relative_length_to_fixed_baseline_pct'
    assert result['winner']['selection_score']==0
    assert result['pool_count']==2
    assert all(s['original_training_score']==0 for s in result['scores'])
    assert len({tuple(s['sample_ids']) for s in result['scores']})==1
    assert selector.archive.of('execution_start'), 'Fresh terminal executions must be charged and journaled'
    before=len(runs)
    assert selector.select(allow_execute=False)==result
    assert len(runs)==before


def test_relative_data_report_has_scale_scores_and_separate_reference_gap(tmp_path):
    from cef.integrated_data import data_report
    engine,row,count=baseline_engine(tmp_path)
    row=prepare_row(engine,row)
    row.update(n_cities=100)
    records=[dict(instance_id='a',valid=True,fitness=0.,objective=3.,elapsed=.1,observation_id='observation')]
    report=data_report([row],records,'source',1,2025)
    assert report['mean_training_score']==0
    assert report['per_instance'][0]['reference_gap_pct']==50
    assert report['by_scale'][0]['n_cities']==100
    assert 'mean_reference_gap_pct' not in report


def test_baseline_denominator_cannot_be_tampered_with(tmp_path):
    engine,row,count=baseline_engine(tmp_path)
    prepared=prepare_row(engine,row)
    prepared['training_baseline']['objective']=9.
    with pytest.raises(ValueError,match='objective changed'):prepare_row(engine,prepared)
    assert len(count)==1


def test_reference_free_probe_reuses_same_actual_baseline_execution(tmp_path):
    from cef.stable_selection import ObjectiveAdapter
    engine,row,count=baseline_engine(tmp_path)
    prepared=prepare_row(engine,row)
    instance=engine.adapter.solver_input(engine.adapter.load(prepared))
    record,reused=engine.shared_measurements.execute_case(engine,
        Path(engine.config['relative_baseline_source']['path']).read_text(),instance,2025,
        active_parallel_cases=1,adapter=ObjectiveAdapter(engine.adapter))
    assert reused and len(count)==1
    assert record['fitness'] is None


def test_explicit_lineage_witness_enables_first_data_task_without_imported_score(tmp_path):
    from cef.paired_data import comparison_sources
    engine,row,count=baseline_engine(tmp_path)
    witness=tmp_path/'previous.py';witness.write_text('def solve(instance,time_limit_s,seed): return {}')
    engine.config['historical_comparison_sources']=[receipt(witness)]
    engine.candidates=lambda: {}
    parent={'source_hash':'current'}
    sources=comparison_sources(engine,parent)
    assert sources[0]=='current' and sources[1]==engine.archive.source(witness.read_text())
    assert not engine.archive.of('measurement')

def test_data_progress_relative_complete_candidate_is_not_max_gap_winner(tmp_path):
    from cef.data_coverage import candidate_state
    from cef.task_experiments import TaskExperiments
    import json
    archive=Archive(tmp_path/'archive')
    contract={'seconds':1}
    measurement=dict(candidate_identity='relative',calibration_source_hash='calibration',plan=[{'id':'a'}],rules=[dict(name='g',parameters={},weight=1,source='generate')],prepared_rows=[{'id':'a','training_baseline':{'objective':3}}],executions=[dict(instance_id='a',valid=True)],cases=[dict(id='a',valid=True,training_score=-2.,observation_contract=contract)])
    path=tmp_path/'measurement.json';path.write_text(json.dumps(measurement))
    archive.add('data_candidate_measurement',dict(candidate_identity='relative',artifact_path=str(path)))
    state=candidate_state(archive,'calibration',contract)
    assert state['best_complete_candidate'] is None
    assert state['candidates'][0]['mean_training_score']==-2
    assert 'mean_reference_gap_pct' not in state['candidates'][0]
    tools=SimpleNamespace(results=tmp_path,_material=lambda _:('text','def solve(instance,time_limit_s,seed): return {}'))
    engine=SimpleNamespace(archive=archive,known_evidence_ids=lambda:set())
    task=TaskExperiments(engine,tools,dict(payload=dict(calibration_source_hash='calibration',calibration_conditions=contract)))
    result=task.update_research('q','candidate','measured',[],'submit',[])
    assert result['ok']
    assert 'context_checkpoint' not in result
    assert result['progress']['data_candidates']['candidates'][0]['mean_training_score']==-2
