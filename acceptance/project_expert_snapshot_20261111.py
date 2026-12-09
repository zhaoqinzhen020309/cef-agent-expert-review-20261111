"""Read-only compact evidence snapshot for the external expert handoff."""
import collections,datetime,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/cef_manual_rounds/continued_s2025_20261111'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            try:yield json.loads(line)
            except json.JSONDecodeError:break
def stamp(t):return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).isoformat()
cfg=read(RUN/'search_config.json')
keys=['solver_time_limit_s','evaluation_workers','max_iterations','manual_rounds','request_timeout_s','model_sampling',
      'tool_max_output_tokens','stream','route','reference_backend_manifest','alternating_data_config','trace_policy']
out={'snapshot_time':datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
     'run':str(RUN),'config':{k:cfg.get(k) for k in keys}}
out['config']['reference_backend_manifest']={k:v for k,v in (cfg.get('reference_backend_manifest') or {}).items() if k not in ('files',)}
events=list(rows(RUN/'search/facts.jsonl'))
out['event_counts']=dict(collections.Counter(r['kind'] for r in events))
out['rounds']=[dict(time=stamp(r['time']),**r['data']) for r in events if r['kind']=='round_complete']
out['candidates']=[r['data'] for r in events if r['kind']=='candidate']
out['packages']=[r['data'] for r in events if r['kind'] in ('package','package_proposed','planner_decision')]
out['tasks']=[]
for path in sorted(RUN.glob('rounds/*/data/agent_task/session/facts.jsonl'))+sorted(RUN.glob('search/agent_tasks/*/session/facts.jsonl')):
    counts=collections.Counter();times={};last=None
    for r in rows(path):
        counts[r['kind']]+=1;times.setdefault(r['kind'],r['time']);last=r
    out['tasks'].append(dict(path=str(path.relative_to(RUN)),counts=dict(counts),
        first_time=stamp(min(times.values())),last_time=stamp(last['time']),last_kind=last['kind']))
out['provider_usage']={}
for folder in ['search','data_agent']:
    per=collections.defaultdict(lambda:collections.Counter());failures=[]
    for r in rows(RUN/folder/'facts.jsonl'):
        d=r['data']
        if r['kind']!='provider_response':continue
        role=d.get('role','unknown');per[role]['responses']+=1
        u=d.get('usage')
        if u:
            for k in ('prompt_tokens','completion_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens'):
                if isinstance(u.get(k),int):per[role][k]+=u[k]
        else:per[role]['unknown_usage']+=1
        if d.get('error_chain'):failures.append(dict(time=stamp(r['time']),role=role,elapsed=d.get('elapsed'),error_chain=d['error_chain']))
    out['provider_usage'][folder]=dict(roles={k:dict(v) for k,v in per.items()},failures=failures)
out['round1_selection']=read(RUN/'rounds/001/data/selection.json')
out['round1_summary']=read(RUN/'rounds/001/round_summary.json')
out['round1_test']=read(RUN/'round_benchmarks/001/summary.json')
out['round2_selection']=read(RUN/'rounds/002/data/selection.json') if (RUN/'rounds/002/data/selection.json').exists() else None
out['baseline_test']=read(ROOT/'experiments/cef_manual_rounds/tsp_s2025_20261110_004744_291083/starting_solver_tsplib29_unrounded_20261111_102715_190307/summary.json')
dest=ROOT/'acceptance/project_expert_snapshot_20261111.json'
dest.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print('Saved',dest)
print(json.dumps({k:out[k] for k in ('snapshot_time','event_counts','tasks','provider_usage')},ensure_ascii=False,indent=2))
