import copy
from pathlib import Path

import pytest

from cef.tasks import TaskAdapter


def tiny():
    return dict(distance_matrix=[[0, 1, 1], [1, 0, 2], [1, 2, 0]],
                coordinates=[[0, 0], [1, 0], [0, 1]], demands=[0, 2, 2], capacity=3, reference=4)


def test_cvrp_objective_checks_capacity_coverage_and_routes():
    adapter = TaskAdapter('cvrp', 'cef_cvrp_eohs256_supplement64_v1')
    assert adapter.score(tiny(), [[1], [2]]) == (4., 0.)
    for bad in ([[1, 2]], [[1], [1], [2]], [[1]], [[0, 1], [2]], [[True], [2]], [[], [1], [2]]):
        with pytest.raises(ValueError):
            adapter.objective(tiny(), bad)


def test_cvrp_solver_never_receives_reference_and_scoring_keeps_negative_gap():
    adapter = TaskAdapter('cvrp')
    instance = tiny()
    instance.update(reference=5, reference_kind='feasible_upper_bound', reference_solution=[[1], [2]])
    bound = adapter.solver_input(instance)
    assert set(bound) == {'distance_matrix', 'coordinates', 'demands', 'capacity'}
    assert adapter.score(instance, [[1], [2]])[1] == pytest.approx(-20)


def test_256_and_64_have_equal_weight_not_equal_instance_weight():
    adapter = TaskAdapter('cvrp', 'cef_cvrp_eohs256_supplement64_v1')
    records = [dict(fitness=0., training_group='original')] * 256
    records += [dict(fitness=20., training_group='supplement')] * 64
    assert adapter.aggregate_fitness(records) == 10.
    assert adapter.aggregate_fitness(records) != 4.


def test_real_restricted_worker_runs_complete_cvrp_solver():
    from cef.runner import Runner
    adapter = TaskAdapter('cvrp')
    result = Runner(2, 1024).case(adapter.seed_source(), adapter, tiny(), 2025)
    assert result['valid'], result
    assert result['objective'] == 4.


def test_real_worker_runs_public_development_and_external_instances():
    from cef.config import load_json
    from cef.runner import Runner
    root=Path(__file__).resolve().parents[1]
    data=load_json(root/'data/cvrp_eohs256/manifest.json');adapter=TaskAdapter('cvrp')
    largest=max(data['train'],key=lambda r:len(adapter.load(r)['demands']))
    for row in (data['train'][0],largest,data['test'][-1]):
        instance=adapter.load(row)
        result=Runner(1,1024).case(adapter.seed_source(),adapter,instance,2025)
        assert result['valid'],(row['id'],result)
        assert adapter.objective(instance,result['solution'])==result['objective']


def test_seeded_cvrp_generator_and_real_reference(tmp_path):
    from cef.cvrp_data import generate_instance, reference_for, UNIFORM_GENERATOR
    a = generate_instance(UNIFORM_GENERATOR, {}, 6, 17, seconds=2)
    b = generate_instance(UNIFORM_GENERATOR, {}, 6, 17, seconds=2)
    assert a == b
    record = reference_for(a, tmp_path, iterations=30, seed=2025)
    assert record['reference_kind'] == 'PyVRP_feasible_upper_bound_original_matrix'
    assert TaskAdapter('cvrp').objective(a, record['solution']) == record['objective']
    assert 'optimal' not in record or record['optimal'] is False


def test_cvrp_formal_audit_requires_256_original_and_64_supplement():
    from cef.data import audit_training
    rows = [dict(id=f'o{i}', split='train', training_group='original', instance=tiny()) for i in range(256)]
    rows += [dict(id=f's{i}', split='train', training_group='supplement', instance=tiny()) for i in range(64)]
    # Duplicate instance contents are not a valid 320-instance training panel.
    with pytest.raises(ValueError):
        audit_training('cvrp', rows, 'cef_cvrp_eohs256_supplement64_v1')


def small_engine(tmp_path):
    from test_cef_alternating import config
    from cef.alternating import AlternatingEngine
    from cef.cvrp_data import PROTOCOL
    c=config(tmp_path);c.update(task='cvrp',original_count=1,manual_rounds=True,max_iterations=None,
        measured_research_loop_v1=True,solver_time_limit_s=.15,agent_task_runtime_v2=True)
    Path(c['warm_start_source']).write_text(TaskAdapter('cvrp').seed_source(),encoding='utf-8')
    original=dict(id='original',split='train',training_group='original',instance=tiny())
    c['data_manifest']=dict(train=[original])
    def provider(engine,n,parent):
        other=tiny();other['reference']=4+n
        return dict(training_protocol=PROTOCOL,train=[original,dict(id='supplement',split='train',
            training_group='supplement',instance=other)])
    from test_cef_alternating import AlgorithmFake
    return AlternatingEngine(c,AlgorithmFake(),provider)


def test_real_cvrp_manual_two_rounds_pause_resume_and_finish(tmp_path):
    e=small_engine(tmp_path)
    first=e.run()
    assert first['status']=='paused',first
    assert first['completed_iterations']==1
    e.archive.root.joinpath('pause.request').write_text('pause')
    assert e.run(manual_next=True)['status']=='paused'
    assert len(e.archive.of('round_complete'))==1
    e.archive.root.joinpath('pause.request').unlink()
    from cef.alternating import AlternatingEngine
    restored=AlternatingEngine(e.frozen_config,e.model,e.data_provider)
    second=restored.run()
    assert second['status']=='paused' and second['completed_iterations']==2,second
    assert restored.finish_manual()['status']=='finished'


def test_real_source_comparison_and_generated_cvrp_probes(tmp_path):
    from cef.task_tools import TaskTools
    from cef.task_experiments import TaskExperiments
    from cef.tool_agents import _training_materials,binding
    from cef.cvrp_data import UNIFORM_GENERATOR
    e=small_engine(tmp_path);e.run()
    tools=TaskTools(tmp_path/'task',dict(_training_materials(e),solver=binding(e.adapter.seed_source()),
        generator=binding(UNIFORM_GENERATOR)),lambda p:None,runtime_v2=True)
    exp=TaskExperiments(e,tools)
    result=exp.compare('solver','solver',['original'],'compare full routes',time_limit_s=.1)
    assert result['conditions']['trace'] is False
    probe=exp.run('solver',generator_id='generator',seeds=[12],n_cities=6,time_limit_s=.1)
    assert probe['ok'],probe
    assert probe['cases'][0]['valid']


def test_cvrp_report_does_not_claim_zero_optimality_bound():
    from cef.cvrp_agents import report
    from cef.integrated_data import render_data_report
    row=dict(id='s',reference=4)
    raw=report([row],[dict(instance_id='s',valid=True,objective=4,fitness=0,elapsed=.1)],'hash',60,2025)
    rendered=render_data_report(raw)
    assert rendered['reference_accuracy']['max_bound_gap_pct'] is None
    assert 'unknown' in rendered['reference_accuracy']['kind']


def test_data_probe_uses_real_reference_and_fixed_final_plan(tmp_path):
    from runCEFCVRP import CONFIG
    from scripts.cef_cvrp_launcher import build_config
    from cef.alternating import AlternatingEngine
    from cef.task_tools import TaskTools
    from cef.task_experiments import TaskExperiments
    from cef.tool_agents import binding
    from cef.cvrp_data import UNIFORM_GENERATOR
    c=build_config(dict(CONFIG,workers=2,solver_seconds=.15),tmp_path)
    c['console_progress']=False
    engine=AlternatingEngine(c,None)
    engine.register('warm_start',engine.adapter.seed_source())
    settings=dict(c['alternating_data_config'],reference_iterations=10,reference_seconds=1,n_cities=6)
    context=dict(root=str(tmp_path/'design'),settings=settings,parent_id='warm_start',
        payload=dict(instance_seeds=list(range(64))))
    tools=TaskTools(tmp_path/'task',{'generator.py':binding(UNIFORM_GENERATOR)},lambda p:None,runtime_v2=True)
    exp=TaskExperiments(engine,tools,context)
    rules=[dict(name='uniform',source_artifact='generator.py',parameters={},weight=1,n_cities=6)]
    result=exp.measure_data_candidate(case_indices=[1,5],rules=rules)
    assert result['ok'],result
    assert result['measured_case_count']==2 and result['formal_case_count']==64
    assert [r['id'] for r in result['cases']]==['supplement_0001','supplement_0005']
    again=exp.measure_data_candidate(case_indices=[1,5],rules=rules)
    assert [r['objective'] for r in again['cases']]==[r['objective'] for r in result['cases']]
    from cef.cvrp_agents import prepare_cases
    prepared,_=prepare_cases(engine,context,tools.resolve_data_proposal(dict(rules=rules)),[1,5])
    assert [r['reference'] for r in result['cases']]==[r['reference'] for r in prepared]


def test_external_evaluation_is_readonly_and_uses_final_selected_source(tmp_path):
    from scripts.cef_cvrp_launcher import evaluate
    from cef.store import Archive,canonical
    from cef.patch import digest
    from cef.cvrp_data import save_row
    e=small_engine(tmp_path);e.run();e.finish_manual()
    final=Path(e.config['run_dir'])/'best_solver.py'
    selected=final.read_text(encoding='utf-8')+'\n# final selection identity\n'
    final.write_text(selected,encoding='utf-8')
    result=__import__('json').loads((final.parent/'result.json').read_text())
    result['best']['source_hash']=digest(selected)
    identity=dict(e.archive.of('manual_finished')[-1],source_hash=digest(selected))
    e.archive.add('manual_finished',identity)
    (final.parent/'result.json').write_text(canonical(result))
    row=save_row(tmp_path/'external_input','private',tiny(),group='test',reference=4,reference_kind='fixture')
    data=tmp_path/'external_manifest.json';data.write_text('{}')
    from cef.data import receipt
    (tmp_path/'test_config.json').write_text(canonical(dict(instances=[row],seconds=.15,seed=2025,workers=1,
        metric='cvrplib_original_distance_reference_gap_pct_v1',data_receipt=receipt(data))))
    before=e.archive.path.read_bytes()
    assert evaluate(tmp_path)==0
    assert e.archive.path.read_bytes()==before
    summary=__import__('json').loads((tmp_path/'external_evaluation/final/summary.json').read_text())
    assert summary['source_hash']==digest(selected)


def test_native_data_delivery_and_algorithm_handoff_on_actual_256_plus_64(tmp_path):
    """Scripted model and cheap scorer; real generators, PyVRP, journals and tools."""
    import json
    from unittest.mock import patch
    from runCEFCVRP import CONFIG
    from scripts.cef_cvrp_launcher import build_config
    from cef.alternating import AlternatingEngine
    from cef.cvrp_agents import CVRPDataProvider
    from cef.cvrp_data import UNIFORM_GENERATOR
    from cef.patch import compose
    cfg=build_config(dict(CONFIG,workers=4),tmp_path)
    cfg['console_progress']=False
    cfg['alternating_data_config'].update(reference_iterations=10,reference_seconds=1,n_cities=6)
    class Native:
        config={}
        def __init__(self):self.calls=[];self.data_turns=0
        def exchange(self,messages,tools,role):
            self.calls.append(role)
            assert len(self.calls)<12, messages[-1]
            if role=='data_designer':
                self.data_turns+=1
                if self.data_turns==1:proposal=dict(rules=[dict(name='invalid',source_artifact='missing.py',parameters={},weight=1)])
                elif self.data_turns==2:proposal=dict(rules=[dict(name='uniform',source=UNIFORM_GENERATOR,parameters={},weight=1,n_cities=6)])
                else:proposal=dict(action='keep_current',reason='Retain the evaluated challenge',evidence_ids=[])
                name='submit_candidate';args=dict(content=json.dumps(proposal))
            else:
                assert role=='planner','prepared complete candidate must not restart Editor'
                parent=engine.best();text=engine.archive.read_source(parent['source_hash'])
                package=dict(package_id='offline_round_'+str(engine.training_epoch),issue='identity-preserving fixture',
                    parent_id=parent['candidate_id'],parent_hash=parent['source_hash'],evidence_ids=[],joint_reason='joint fixture',
                    edits=[dict(edit_id='A',purpose='A',prediction='unchanged routes',exact_replacements=[dict(old='import time',new='import time\n# A')]),
                           dict(edit_id='B',purpose='B',prediction='unchanged routes',exact_replacements=[dict(old='import random',new='import random\n# B')])])
                source=compose(text,package)['PAB'];identifier='source:'+engine.archive.source(source)
                name='submit_solver_candidate';args=dict(parent_id=parent['candidate_id'],source_id=identifier,package=package)
            return dict(message=dict(role='assistant',content=None,tool_calls=[dict(id='c'+str(len(self.calls)),type='function',
                function=dict(name=name,arguments=json.dumps(args)))]),finish_reason='tool_calls')
    model=Native();engine=AlternatingEngine(cfg,model,CVRPDataProvider(cfg['alternating_data_config'],model))
    def quick(source,adapter,instance,seed,**kw):
        if kw.get('on_started'):kw['on_started']()
        solution=[[i] for i in range(1,len(instance['demands']))]
        objective,fitness=adapter.score(instance,solution)
        return dict(valid=True,solution=solution,objective=objective,fitness=fitness,elapsed=.001,error=None,
            started=True,wallclock_s=.002)
    with patch.object(engine.runner,'case',side_effect=quick):
        first=engine.run()
    assert first['status']=='paused',first
    assert len(engine.rows)==320
    assert sum(r['training_group']=='original' for r in engine.rows)==256
    assert sum(r['training_group']=='supplement' for r in engine.rows)==64
    assert len(engine.archive.of('round_complete'))==1
    from cef.tool_agents import _training_materials
    materials=_training_materials(engine)
    assert len(materials['training_cases.json']['value'])==320
    assert 'editor' not in model.calls
    assert model.data_turns==2  # Rejected field repaired within same Agent task.
    score=engine.best()
    assert score['fitness']==pytest.approx(sum(score['training_group_scores'].values())/2)
    # Same task resumes without sending any new model request or regenerating data.
    before=len(model.calls)
    with patch.object(engine.runner,'case',side_effect=quick):assert engine.run()['status']=='paused'
    assert len(model.calls)==before
    with patch.object(engine.runner,'case',side_effect=quick):second=engine.run(manual_next=True)
    assert second['status']=='paused' and second['completed_iterations']==2,second
    with patch.object(engine.runner,'case',side_effect=quick):
        selection=engine.select_output()
        assert selection['pool_count']==64
        assert engine.finish_manual()['status']=='finished'
    assert len(engine.archive.of('manual_finished'))==1
