"""Read-only branch coverage predicates and selected-data accounting. No solver execution."""
import ast,collections,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.tasks import TaskAdapter
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606'
OUT=RUN/'analysis_agent_efficiency_20261109';OUT.mkdir(exist_ok=True)
source=(RUN/'search/best_solver.py').read_text(encoding='utf-8');tree=ast.parse(source)
constants={}
for node in tree.body:
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('PAIR_SAMPLE_CAP','LATTICE_DISTINCT_FRACTION'):
        constants[node.targets[0].id]=ast.literal_eval(node.value)
def classify(row):
    d=TaskAdapter('tsp').load(row)['distance_matrix'];seen=set();total=0
    for i in range(len(d)):
        for j in range(i+1,len(d)):
            seen.add(d[i][j]);total+=1
            if total>=constants['PAIR_SAMPLE_CAP']:break
        if total>=constants['PAIR_SAMPLE_CAP']:break
    fraction=len(seen)/total
    return dict(id=row['id'],n=len(d),distinct_fraction=fraction,lattice=fraction<constants['LATTICE_DISTINCT_FRACTION'])
freeze=json.loads((RUN/'test/freeze.json').read_text(encoding='utf-8'))
test=[classify(r) for r in freeze['benchmark']]
c=json.loads((RUN/'search_config.json').read_text(encoding='utf-8'))
original=[classify(r) for r in c['data_manifest']['train'][:64]]
data=[]
for number in range(1,11):
    root=RUN/'rounds'/f'{number:03d}'/'data'
    selection=json.loads((root/'selection.json').read_text(encoding='utf-8'))
    manifest=json.loads((root/'supplement_manifest.json').read_text(encoding='utf-8'))
    cases=[classify(r) for r in manifest['train']]
    data.append(dict(round=number,selected=selection.get('selected'),old_gap=selection.get('old_mean_gap_pct'),
        new_gap=selection.get('new_mean_gap_pct'),error=selection.get('error'),selected_lattice=sum(x['lattice'] for x in cases),
        distinct_min=min(x['distinct_fraction'] for x in cases),distinct_max=max(x['distinct_fraction'] for x in cases)))
tools=collections.Counter();restarts=0;failures=0;calls=0
paths=list((RUN/'search/agent_tasks').glob('*/session/facts.jsonl'))+list((RUN/'rounds').glob('*/data/agent_task/session/facts.jsonl'))
for path in paths:
    for line in path.open(encoding='utf-8'):
        e=json.loads(line);d=e['data']
        if e['kind']=='context_restarted':restarts+=1
        if e['kind']=='tool_started':calls+=1;tools[d['call']['function']['name']]+=1
        if e['kind']=='tool_completed' and isinstance(d.get('result'),dict) and d['result'].get('error'):failures+=1
result=dict(constants=constants,test=test,original_lattice=sum(x['lattice'] for x in original),
    data_rounds=data,tool_calls=calls,errors=failures,tools=tools,context_restarts=restarts)
(OUT/'mechanism.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(result,ensure_ascii=True),flush=True)
