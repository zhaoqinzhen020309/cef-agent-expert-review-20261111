"""Analyze completed saved round 2; read-only, no model/solver execution."""
import collections,datetime,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'experiments/cef_manual_rounds/continued_s2025_20261111'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def records(p):
    with p.open(encoding='utf-8') as f:
        for line in f:
            try:yield json.loads(line)
            except json.JSONDecodeError:break
def stamp(t):return datetime.datetime.fromtimestamp(t,datetime.timezone(datetime.timedelta(hours=8))).isoformat()
events=list(records(RUN/'search/facts.jsonl'))
start=next(e for e in events if e['kind']=='manual_step_requested' and e['data']['target_round']==2)['time']
finish=next(e for e in events if e['kind']=='round_complete' and e['data']['round']==2)['time']
selected=[e for e in events if start<=e['time']<=finish]
report=dict(start=stamp(start),finish=stamp(finish),wallclock_hours=(finish-start)/3600,
  round1=read(RUN/'rounds/001/round_summary.json'),round2=read(RUN/'rounds/002/round_summary.json'),
  test1={k:v for k,v in read(RUN/'round_benchmarks/001/summary.json').items() if k!='cases'},
  test2={k:v for k,v in read(RUN/'round_benchmarks/002/summary.json').items() if k!='cases'},
  selection=read(RUN/'rounds/002/data/selection.json'))
report['candidates']=[r['data'] for r in selected if r['kind']=='candidate']
report['measurements']=[{k:v for k,v in r['data'].items() if k!='execution_ids'} for r in selected if r['kind']=='measurement']
report['packages']=[]
for r in selected:
    if r['kind']=='package':
        p=r['data'].get('package',r['data'])
        report['packages'].append({k:v for k,v in p.items() if k!='edits'}|dict(edits=[{k:v for k,v in e.items() if k!='exact_replacements'} for e in p.get('edits',[])]))
report['counts']=dict(collections.Counter(r['kind'] for r in selected))
report['tasks']=[]
for path in [RUN/'rounds/002/data/agent_task/session/facts.jsonl',*sorted((RUN/'search/agent_tasks').glob('step_1_*/session/facts.jsonl'))]:
    rr=list(records(path));counter=collections.Counter(r['kind'] for r in rr)
    report['tasks'].append(dict(path=str(path.relative_to(RUN)),first=stamp(rr[0]['time']),last=stamp(rr[-1]['time']),seconds=rr[-1]['time']-rr[0]['time'],counts=dict(counter)))
report['usage']={}
for root in ('search','data_agent'):
    for r in records(RUN/root/'facts.jsonl'):
        if not start<=r['time']<=finish or r['kind']!='provider_response':continue
        d=r['data'];role=d.get('role','unknown');counts=report['usage'].setdefault(role,collections.Counter());counts['requests']+=1
        if d.get('usage'):
            for k in ('prompt_tokens','completion_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens'):
                counts[k]+=d['usage'].get(k) or 0
        else:counts['unknown_usage_requests']+=1
report['failures']=[dict(time=stamp(r['time']),kind=r['kind'],data=r['data']) for r in selected if r['kind'] in ('failure','reference_waiting')]
a=read(RUN/'round_benchmarks/001/summary.json');b=read(RUN/'round_benchmarks/002/summary.json')
aa={r['instance_id']:r for r in a['cases']};bb={r['instance_id']:r for r in b['cases']}
report['test_changes']=[dict(id=k,round1_gap=aa[k]['gap_pct'],round2_gap=bb[k]['gap_pct'],difference_pp=bb[k]['gap_pct']-aa[k]['gap_pct'],same_path=aa[k]['solution']==bb[k]['solution']) for k in aa if abs(bb[k]['gap_pct']-aa[k]['gap_pct'])>1e-9]
report['top_test_gaps']=sorted([dict(id=k,gap=r['gap_pct']) for k,r in bb.items()],key=lambda r:r['gap'],reverse=True)[:6]
dest=ROOT/'acceptance/round2_analysis_20261111.json';dest.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
