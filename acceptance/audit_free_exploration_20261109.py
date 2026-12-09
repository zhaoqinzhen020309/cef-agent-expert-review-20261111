"""Read-only audit of historical exploration; no models or solver execution."""
from collections import Counter, defaultdict
import hashlib,json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606'
OUT=ROOT/'acceptance/free_exploration_audit_20261109';OUT.mkdir(exist_ok=True)
sessions=[];all_rows=[];response_sizes=Counter();error_counts=Counter();python_keys=defaultdict(list)
paths=list((RUN/'search/agent_tasks').glob('*/session/facts.jsonl'))+list((RUN/'rounds').glob('*/data/agent_task/session/facts.jsonl'))
for path in paths:
    rows=[];reads=Counter();scripts={};rereads=[];submitted=None;role=None
    for line in path.open(encoding='utf-8'):
        if not any('"kind": "'+kind+'"' in line for kind in ('identity','model_completed','tool_completed','submitted')):continue
        event=json.loads(line);data=event['data'];kind=event['kind']
        if kind=='identity':role=data['role']
        elif kind=='submitted':submitted=data.get('value')
        elif kind=='model_completed':
            response_sizes[len((data.get('response',{}).get('message') or {}).get('tool_calls') or [])]+=1
        elif kind=='tool_completed':
            call=data['call'].get('function') or {};name=call.get('name');result=data.get('result') or {}
            try:args=json.loads(call.get('arguments','{}'))
            except (TypeError,ValueError):args={}
            if not isinstance(args,dict):args={}
            error=result.get('error') if isinstance(result,dict) else None
            row=dict(turn=data['turn'],name=name,ok=not bool(error),error=error,
                time=event['time'],path=str(path.relative_to(RUN)),role=role)
            if name=='write_file' and result.get('ok'):
                scripts[args.get('relative_path')]=args.get('content','')
                row.update(target=args.get('relative_path'),characters=len(args.get('content','')))
            if name=='read_artifact' and result.get('ok'):
                key=(args.get('artifact_id'),args.get('offset',0),args.get('limit',8000),result.get('sha256'))
                reads[key]+=1
                if reads[key]>1:rereads.append(dict(turn=data['turn'],artifact=args.get('artifact_id')))
                row.update(target=args.get('artifact_id'),offset=args.get('offset',0),limit=args.get('limit',8000))
            if name=='run_python':
                source=args.get('code',scripts.get(args.get('script_path'),''))
                row.update(target=args.get('script_path','inline'),source_excerpt=source[:900],
                    script_sha256=result.get('script_sha256'),seconds=result.get('wallclock_s'),
                    inputs=args.get('input_artifact_ids'),stdout=str(result.get('stdout',''))[:650],
                    result_excerpt=str(result.get('result'))[:650])
                key=json.dumps(dict(script_sha256=result.get('script_sha256'),inputs=result.get('input_sha256'),
                    sources=result.get('source_sha256'),parameters=result.get('parameters')),sort_keys=True)
                if result.get('script_sha256') and 'input_sha256' in result:
                    python_keys[(str(path),key)].append(data['turn'])
            if name=='run_solver_experiment':
                row.update(arguments=args,artifact=result.get('artifact_id'))
                cases=result.get('cases') or []
                row.update(cases=len(cases),conditions=result.get('conditions'),
                    valid=sum(bool(c.get('valid')) for c in cases),
                    reference_gaps=[c.get('reference_gap_pct') for c in cases])
            if error:error_counts[str(error)[:180]]+=1
            rows.append(row)
    all_rows.extend(rows)
    sessions.append(dict(path=str(path.relative_to(RUN)),role=role,calls=len(rows),
        tools=dict(Counter(r['name'] for r in rows)),errors=sum(not r['ok'] for r in rows),
        repeated_same_version_read_ranges=rereads,submitted=submitted))
duplicates=[dict(task=task,turns=turns) for (task,key),turns in python_keys.items() if len(turns)>1]
out=dict(sessions=sessions,response_tool_call_counts=dict(response_sizes),
    exact_same_bound_python_repetitions=duplicates,errors=error_counts.most_common(25),
    note='Exact repetitions are candidates for review, not automatically waste. Script execution may depend on time; no solver result is memoized by this audit.')
(OUT/'audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
with (OUT/'tool_timeline.jsonl').open('w',encoding='utf-8',newline='\n') as stream:
    for row in all_rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
print('response_tool_call_counts',dict(response_sizes))
print('exact_python_repeat_groups',len(duplicates),'extra_calls',sum(len(r['turns'])-1 for r in duplicates))
print('repeated_reads',sum(len(r['repeated_same_version_read_ranges']) for r in sessions))
print('top_sessions',json.dumps([{k:r[k] for k in ('path','role','calls','tools','errors')} for r in sorted(sessions,key=lambda x:x['calls'],reverse=True)[:5]]))
print('out',OUT)
