"""Read-only snapshot of committed CEF records; never repairs live journals."""
import json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
run=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677_recovered_20261108_101704'
def records(path):
    if not path.is_file():return
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            if not line.endswith('\n'):break
            yield json.loads(line)
rows=list(records(run/'search/facts.jsonl'));counts=Counter(r['kind'] for r in rows)
print('events',{k:counts[k] for k in ('candidate','measurement','package','round_complete','training_epoch','data_round_complete','failure','termination')})
for kind in ('measurement','training_epoch','data_round_complete'):
    matches=[r['data'] for r in rows if r['kind']==kind]
    if matches:
        value=matches[-1]
        print(kind,{k:v for k,v in value.items() if k in ('candidate_id','fitness','valid','evaluation_epoch','round','selected','status','training_group_scores','source_hash','selection')})
print('final_test_summary_exists',(run/'test/summary.json').is_file())
task=run/'search/agent_tasks/step_0_planner/session/facts.jsonl'
session=list(records(task));print('planner_events',dict(Counter(r['kind'] for r in session)))
for name in ('old_evaluation','new_evaluation','selection'):
    path=run/'rounds/001/data'/f'{name}.json'
    if path.is_file():
        value=json.loads(path.read_text());print(name,{k:v for k,v in value.items() if k in ('valid','mean_reference_gap_pct','selected','old_mean_gap_pct','new_mean_gap_pct','error')})
for role,relative in [('search','search'),('data','data_agent')]:
    total=0;cached=0;output=0;unknown=0;calls=0
    for r in records(run/relative/'facts.jsonl'):
        if r['kind']=='provider_request':calls+=1
        if r['kind']=='charge' and r['data'].get('resource')=='llm_tokens':
            d=r['data']
            if d.get('usage_known'):
                total+=d.get('input_tokens',0)+d.get('output_tokens',0);cached+=d.get('cached_input_tokens',0);output+=d.get('output_tokens',0)
            else:unknown+=1
    print('usage',role,dict(requests=calls,known_total_tokens=total,cached_input_tokens=cached,output_tokens=output,unknown_requests=unknown))
