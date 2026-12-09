import json
from pathlib import Path
root=Path(__file__).resolve().parents[1]/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606'
stats=json.loads((root/'analysis_agent_efficiency_20261109/log_accounting.json').read_text(encoding='utf-8'))
by={s['path']:s for s in stats['sessions']};out=[]
for path in (root/'search/agent_tasks').glob('*planner/session/facts.jsonl'):
    for line in path.open(encoding='utf-8'):
        if '"kind": "submitted"' not in line:continue
        event=json.loads(line)
        if event['kind']!='submitted':continue
        value=event['data']['value'];s=by[str(path.relative_to(root))]
        out.append(dict(task=path.parent.parent.name,action=value.get('action'),responses=s['responses'],minutes=s['minutes']))
(root/'analysis_agent_efficiency_20261109/planner_deliveries.json').write_text(json.dumps(out,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(out));print('non revise totals',sum(x['responses'] for x in out if x['action']!='revise'),sum(x['minutes'] for x in out if x['action']!='revise'))
