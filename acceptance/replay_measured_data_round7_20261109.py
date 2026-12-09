"""Actual historical generator/calibration-solver replay through the new tool."""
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
folder=ROOT/'acceptance'/('measured_data_round7_'+datetime.now().strftime('%Y%m%d_%H%M%S'));folder.mkdir()
config=json.loads((RUN/'search_config.json').read_text(encoding='utf-8'))
config.update(run_dir=str(folder/'search'),diagnostic_run=True,diagnostic_train_limit=2,
              measured_research_loop_v1=True,tool_context_window_tokens=1000000,console_progress=True)
engine=AlternatingEngine(config,None)
engine.register('calibration',payload['calibration_solver'])
assert engine.candidates()['calibration']['source_hash']==payload['calibration_source_hash']
settings=copy.deepcopy(config['alternating_data_config'])
context=dict(root=folder/'data',settings=settings,payload=payload,parent_id='calibration')
tools=TaskTools(folder/'task',{},lambda p:dict(accepted=False),runtime_v2=True)
tools._write('candidate.json',json.dumps(proposal))
indices=[0,32]
(folder/'freeze.json').write_text(json.dumps(dict(historical_run=str(RUN),indices=indices,
    input_sha256={name:file_hash(historical/name) for name in ('model_input.json','proposal.json','new_evaluation.json')},
    calibration_source_hash=payload['calibration_source_hash'],solver_seconds=payload['solver_seconds'],
    solver_seed=payload['solver_seed'],workers=engine.workers,actual_parallel_cases=len(indices),
    purpose='Two fixed-plan cases through the real new tool; no Agent/model call. Not a new algorithm-quality experiment.'),indent=2),encoding='utf-8',newline='\n')
tools.enable_data_measurement(TaskExperiments(engine,tools,data_context=context).measure_data_candidate)
result=tools.dispatch('measure_data_candidate',dict(candidate_path='candidate.json',case_indices=indices))
(folder/'tool_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
assert result['ok'],result
comparisons=[]
for row in result['cases']:
    previous=next(r for r in old['per_instance'] if r['id']==row['id'])
    comparisons.append(dict(id=row['id'],old_reference=previous['reference'],new_reference=row['reference'],
        old_gap_pct=previous['reference_gap_pct'],new_gap_pct=row['reference_gap_pct'],
        absolute_gap_difference=abs(row['reference_gap_pct']-previous['reference_gap_pct'])))
    assert abs(row['reference']-previous['reference'])<1e-9
    assert comparisons[-1]['absolute_gap_difference']<1e-8
(folder/'verification.json').write_text(json.dumps(dict(passed=True,comparisons=comparisons,
    solver_executions=len(engine.archive.of('execution_start')),model_requests=0,
    scope='Measurement consistency on selected historical cases. Agent autonomous choice and full-search quality require the next formal experiment.'),indent=2),encoding='utf-8',newline='\n')
print('Replay passed:',folder,flush=True)
print(json.dumps(comparisons),flush=True)
