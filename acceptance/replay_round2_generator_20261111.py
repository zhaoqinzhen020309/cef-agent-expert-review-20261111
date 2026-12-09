"""Replay frozen geometry only; no LLM, reference or TSP solve."""
import json,time
from pathlib import Path
import numpy as np
from cef.instance_design import generate_coordinates

def main():
    root=Path(__file__).resolve().parents[1]
    run=root/'experiments/cef_manual_rounds/continued_s2025_20261111'
    payload=json.loads((run/'rounds/002/data/model_input.json').read_text(encoding='utf-8'))
    old=json.loads((run/'rounds/001/data/supplement_manifest.json').read_text(encoding='utf-8'))
    rules={rule['version']:rule for rule in payload['current_rules']}
    start=time.monotonic();cases=[]
    for index,row in enumerate(old['train']):
        rule=rules[row['rule_version']]
        savedsource=Path(row['source']['generator']['path']).read_text(encoding='utf-8')
        savedparameters=json.loads(Path(row['source']['parameters']['path']).read_text(encoding='utf-8'))
        with np.load(row['path'],allow_pickle=False) as data:coordinates=data['coordinates']
        fresh=np.asarray(generate_coordinates(rule['source'],rule['parameters'],100,payload['instance_seeds'][index],5))
        cases.append(dict(id=row['id'],source_equal=rule['source']==savedsource,
            parameters_equal=rule['parameters']==savedparameters,
            seed_equal=payload['instance_seeds'][index]==row['generator_seed'],
            coordinates_equal=bool(np.array_equal(coordinates,fresh)),
            max_coordinate_difference=float(np.max(np.abs(coordinates-fresh)))))
    result=dict(scope='Bound round-2 current rules, actual fixed instance seeds and retained supplement64',
        cases=cases,count=len(cases),all_equal=all(all(c[k] for k in ('source_equal','parameters_equal','seed_equal','coordinates_equal')) for c in cases),
        elapsed_s=time.monotonic()-start,llm_requests=0,tsp_solver_runs=0,reference_runs=0)
    path=root/'acceptance/round2_generator_replay_20261111.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k!='cases'},ensure_ascii=False))

if __name__=='__main__':main()
