"""Real workers and native tool submissions across a whole new-protocol round."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

from cef.alternating import AlternatingEngine,DataRoundProvider
from cef.data import receipt
from cef.patch import compose,digest
from cef.relative_baseline import PROTOCOL
from cef.research_policy import DATA_SOURCE,DEFAULT_SOURCE
from test_cef_integrated import small_fixture,GEN
from test_cef_alternating import AlgorithmFake
from test_cef_tool_agents import NativeFake


def test_native_relative_round_adopts_actual_scales_and_resumes_without_models(tmp_path):
    config,settings=small_fixture(tmp_path,rounds=1)
    # Keep a fixed supplemental cardinality across epochs, as formal64 does.
    extra=copy.deepcopy(config['data_manifest']['train'][-1]);extra['id']='supplement_0002'
    config['data_manifest']['train'].append(extra)
    config['evaluation_seed_manifest'][extra['id']]=2025
    manifest=Path(config['data_manifest']['supplement_manifest']['path'])
    old=json.loads(manifest.read_text());old['train'].append(extra)
    manifest.write_text(json.dumps(old));config['data_manifest']['supplement_manifest']=receipt(manifest)
    config.update(training_protocol=PROTOCOL,manual_rounds=True,max_iterations=None,
        agent_task_runtime_v2=True,agent_tool_loop_v1=True,measured_research_loop_v1=True,
        exploration_efficiency_v1=True,research_workflow_tools_v1=True,data_discrimination_v1=True,
        tool_timeout_s=5,tool_max_turns=None,tool_max_output_tokens=2048,
        evaluation_workers=2,diagnostic_train_limit=5)
    config.update(solver_time_limit_s=2.,memory_mb=1024)
    config['data_manifest']['training_protocol']=PROTOCOL
    config['relative_baseline_source']=receipt(config['warm_start_source'])
    witness=tmp_path/'previous_parent.py'
    witness.write_text(Path(config['warm_start_source']).read_text()+'\n# historical source, no scores\n')
    config['historical_comparison_sources']=[receipt(witness)]
    # The bootstrap supplement lacks the declared new-protocol scope. A valid
    # covering proposal must become eligible without inventing a numerical gain.
    policy=tmp_path/'data_policy.py'
    policy.write_text(DATA_SOURCE)
    config['data_policy_source']={'source':policy.read_text(),'source_hash':digest(policy.read_text())}
    config['research_policy_source']={'source':DEFAULT_SOURCE,'source_hash':digest(DEFAULT_SOURCE)}
    settings.update(instances=3,training_protocol=PROTOCOL,training_city_counts=[100,500,1000],
                    agent_tool_loop_v1=True,reference_workers=1)
    proposal=dict(rules=[dict(name=str(n),source=GEN,parameters={},weight=1,n_cities=n)
                         for n in (100,500,1000)],reason='integration size coverage')
    from cef.instance_design import design_seeds
    from cef.recipes import normalize_rules,dispatch
    for seed in range(100):
        if {r['n_cities'] for r in dispatch(normalize_rules(proposal),design_seeds(seed,3))}=={100,500,1000}:
            settings['data_seed']=seed
            break
    engine=AlternatingEngine(config,None)
    source=Path(config['warm_start_source']).read_text()
    engine.register('warm_start',source,initialization='explicit warm start')
    payload=dict(parent_id='warm_start',parent_hash=digest(source))
    package=AlgorithmFake().call('editor',payload)
    child=compose(source,package)['PAB'];source_id='source:'+engine.archive.source(child)
    model=NativeFake([
        ('write_file',dict(relative_path='candidate.json',content=json.dumps(proposal))),
        ('submit_candidate',dict(path='candidate.json')),
        ('submit_solver_candidate',dict(parent_id='warm_start',source_id=source_id,package=package)),
    ])
    engine.model=model;engine.data_provider=DataRoundProvider(settings,model)
    with patch('cef.integrated_data.independent_reference',side_effect=AssertionError('SCIP forbidden')):
        result=engine.run()
    assert result['status']=='paused',result['reason']
    assert not model.actions
    assert len(engine.archive.of('round_complete'))==1
    assert len(engine.archive.of('package'))==1
    assert not any(r.get('role')=='editor' for r in engine.archive.of('agent_task_complete'))
    supplement=[r for r in engine.rows if r.get('training_group')=='supplement']
    assert {r['n_cities'] for r in supplement}=={100,500,1000}
    assert all(r.get('training_baseline') for r in engine.rows)
    report=engine.state()['current_training_report']
    assert 'training_score' in report and 'mean_gap_pct' not in report
    before=len(model.messages)
    resumed=AlternatingEngine(config,model,DataRoundProvider(settings,model))
    with patch.object(resumed.runner,'case',side_effect=AssertionError('Completed round cannot rerun')):
        second=resumed.run()
    assert second['status']=='paused'
    assert len(model.messages)==before
