"""Read-only log accounting and mechanism evidence; no model calls or solver runs."""
import collections,json,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606'
OUT=RUN/'analysis_agent_efficiency_20261109';OUT.mkdir(exist_ok=True)
roles=collections.defaultdict(lambda:dict(requests=0,success=0,failed=0,input=0,cached=0,output=0,reasoning=0,seconds=0,inputs=[],max_messages=0))
milestones=[];top_requests=[]
for stage in ('search','data_agent'):
    path=RUN/stage/'facts.jsonl'
    if not path.exists():continue
    for line in path.open(encoding='utf-8'):
        e=json.loads(line);d=e['data']
        if e['kind']=='provider_request':
            r=roles[d['role']];r['requests']+=1;r['max_messages']=max(r['max_messages'],len(d.get('messages',[])))
        elif e['kind']=='provider_response':
            r=roles[d['role']];r['seconds']+=d.get('elapsed',0)
            r['failed' if d.get('error_chain') else 'success']+=1
            u=d.get('usage') or {}
            r['input']+=u.get('prompt_tokens',0);r['output']+=u.get('completion_tokens',0)
            r['cached']+=u.get('prompt_cache_hit_tokens',u.get('prompt_tokens_details',{}).get('cached_tokens',0))
            r['reasoning']+=u.get('completion_tokens_details',{}).get('reasoning_tokens',0)
            if u:r['inputs'].append(u['prompt_tokens'])
        elif stage=='search' and e['kind'] in ('data_round_start','data_round_complete','round_complete','training_epoch'):
            milestones.append(dict(time=e['time'],kind=e['kind'],round=d.get('round')))
sessions=[];errors=collections.Counter();tool_types=collections.Counter();read_ids=collections.Counter()
paths=list((RUN/'search/agent_tasks').glob('*/session/facts.jsonl'))+list((RUN/'rounds').glob('*/data/agent_task/session/facts.jsonl'))
samples=[]
for path in paths:
    events=[json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
    identity=next(e['data'] for e in events if e['kind']=='identity')
    counts=collections.Counter(e['kind'] for e in events)
    records=dict(path=str(path.relative_to(RUN)),role=identity['role'],responses=counts['model_completed'],
        calls=counts['tool_started'],minutes=(events[-1]['time']-events[0]['time'])/60,errors=0,
        tool_counts=collections.Counter(),first_time=events[0]['time'],last_time=events[-1]['time'])
    for e in events:
        if e['kind']=='tool_started':
            d=e['data'];name=d.get('call',{}).get('function',{}).get('name','?')
            if not isinstance(name,str):name=str(name)
            tool_types[name]+=1;records['tool_counts'][name]+=1
        if e['kind']=='tool_completed':
            d=e['data'];result=d.get('result',{})
            if isinstance(result,dict) and (result.get('error') or result.get('is_error')):
                text=str(result.get('error') or result)
                errors[text[:150]]+=1;records['errors']+=1
                if len(samples)<4:samples.append(d)
    sessions.append(records)
for r in roles.values():
    r['median_input']=statistics.median(r['inputs']) if r['inputs'] else None
    r['max_input']=max(r['inputs'],default=0);r.pop('inputs')
    r['cache_fraction']=r['cached']/r['input'] if r['input'] else None
result=dict(roles=dict(roles),sessions=sessions,milestones=milestones,tool_types=tool_types,
            tool_errors=errors.most_common(18),error_samples=samples)
(OUT/'log_accounting.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print('ROLES',json.dumps(dict(roles),ensure_ascii=True),flush=True)
print('TOOLS',tool_types,flush=True);print('ERRORS',errors.most_common(12),flush=True)
print('SESSION_SUMMARY',json.dumps([dict(role=r,responses=sum(s['responses'] for s in sessions if s['role']==r),
    tasks=sum(s['role']==r for s in sessions),errors=sum(s['errors'] for s in sessions if s['role']==r)) for r in roles]),flush=True)
print('LONGEST',json.dumps(sorted(sessions,key=lambda s:s['responses'],reverse=True)[:5],ensure_ascii=True),flush=True)
print('ERROR_SAMPLE',json.dumps(samples[:1],ensure_ascii=True)[:1200],flush=True)
