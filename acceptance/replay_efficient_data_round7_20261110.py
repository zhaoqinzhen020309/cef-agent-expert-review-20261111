"""Real saved generator/solver through the efficient batch path; no model call."""
import copy,json,sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.alternating import AlternatingEngine
from cef.task_tools import TaskTools
from cef.task_experiments import TaskExperiments
from cef.config import file_hash
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606'
historical=RUN/'rounds/007/data'
payload=json.loads((historical/'model_input.json').read_text(encoding='utf-8'))
proposal=json.loads((historical/'proposal.json').read_text(encoding='utf-8'))
old=json.loads((historical/'new_evaluation.json').read_text(encoding='utf-8'))['report']
folder=ROOT/'acceptance'/('efficient_data_round7_'+datetime.now().strftime('%Y%m%d_%H%M%S'));folder.mkdir()
config=json.loads((RUN/'search_config.json').read_text(encoding='utf-8'))
config.update(run_dir=str(folder/'search'),diagnostic_run=True,diagnostic_train_limit=2,
    measured_research_loop_v1=True,exploration_efficiency_v1=True,tool_context_window_tokens=1000000,console_progress=True)
engine=AlternatingEngine(config,None);engine.register('calibration',payload['calibration_solver'])
assert engine.candidates()['calibration']['source_hash']==payload['calibration_source_hash']
settings=copy.deepcopy(config['alternating_data_config'])
context=dict(root=folder/'data',settings=settings,payload=payload,parent_id='calibration')
tools=TaskTools(folder/'task',{},lambda p:dict(accepted=False),runtime_v2=True)
aliased=copy.deepcopy(proposal)
for i,rule in enumerate(aliased['rules']):
    name=f'generator_{i}.py';tools._write(name,rule.pop('source'));rule['source_artifact']=name
tools._write('candidate.json',json.dumps(aliased))
experiments=TaskExperiments(engine,tools,data_context=context)
tools.enable_data_measurement(experiments.measure_data_candidate);tools.enable_efficiency('data_designer')
tools.experiment_batch=experiments.run_batch
indices=[0,32]
freeze=dict(historical_run=str(RUN),indices=indices,
    input_sha256={name:file_hash(historical/name) for name in ('model_input.json','proposal.json','new_evaluation.json')},
    calibration_source_hash=payload['calibration_source_hash'],solver_seconds=payload['solver_seconds'],
    solver_seed=payload['solver_seed'],workers=engine.workers,actual_parallel_cases=len(indices),model_requests=0)
(folder/'freeze.json').write_text(json.dumps(freeze,indent=2),encoding='utf-8',newline='\n')
args=dict(question='Measure the same fixed historical cases with the real reference and calibration solver.',
    jobs=[dict(tool='measure_data_candidate',arguments=dict(candidate_path='candidate.json',case_indices=indices))],
    handoff='Candidate and measured evidence are saved; next design must use the actual measured gaps.')
result=tools.dispatch('run_experiment_batch',args)
(folder/'tool_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
assert result['ok'],result
detail=json.loads((tools.results/result['experiments'][0]['result']['artifact_id'].split(':',1)[1]).read_text())
comparisons=[]
for row in detail['cases']:
    previous=next(r for r in old['per_instance'] if r['id']==row['id'])
    comparisons.append(dict(id=row['id'],old_reference=previous['reference'],new_reference=row['reference'],
        old_gap_pct=previous['reference_gap_pct'],new_gap_pct=row['reference_gap_pct']))
    assert abs(row['reference']-previous['reference'])<1e-9
    assert abs(row['reference_gap_pct']-previous['reference_gap_pct'])<1e-8
count=len(engine.shared_measurements.archive.of('observation'))
repeated=tools.dispatch('run_experiment_batch',args)
assert repeated['ok'] and len(engine.shared_measurements.archive.of('observation'))==count
verification=dict(passed=True,comparisons=comparisons,solver_observations=count,model_requests=0,
    repeated_batch_new_observations=0,scope='Measurement/batch/cache consistency, not autonomous search quality or token savings.')
(folder/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8',newline='\n')
print('Replay passed:',folder,flush=True)
