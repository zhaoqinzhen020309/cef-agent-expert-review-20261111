"""Offline analysis of immutable completed records; no model or solver execution."""
import ast
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[3]
RUN=ROOT/'experiments/pab_generation_repeats/tsp_s2025_20261028_141849_621326'
OLD=ROOT/'experiments/pab_generation_repeats/tsp_s2025_20261028_135123_026229'
OUT=Path(__file__).resolve().parent

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def mean(rows,key): return statistics.fmean(r[key] for r in rows)
def facts(path): return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]
def write(path,value):
    with Path(path).open('w',encoding='utf-8',newline='\n') as stream: json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)

protected=[RUN/'search/facts.jsonl',RUN/'search/result.json',RUN/'test/results.jsonl',RUN/'test/summary.json']
before={str(p):sha(p) for p in protected}
records=facts(RUN/'search/facts.jsonl')
def rows(kind): return [r['data'] for r in records if r['kind']==kind]
config=read(RUN/'search_config.json'); result=read(RUN/'search/result.json')
candidates={r['candidate_id']:r for r in rows('candidate')}
providers=rows('provider_response'); calls=rows('model_response')
executions=rows('execution'); event_rows=[r for r in records if r['kind']=='contrast']
package_map={r['step']:r['package'] for r in rows('package')}

def source(candidate):
    return (RUN/'search/sources'/f"{candidates[candidate]['source_hash']}.py").read_text(encoding='utf-8')
def inventory(program):
    return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(program)) if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}

trajectory=[]; details=[]; best=float('inf')
edit_semantics=[]
for number,wrapped in enumerate(event_rows,1):
    event=wrapped['data']; step=event['event_id'].split(':')[0]
    cid=event['variant_ids']['PAB']; parent=event['parent_id']; score=event['scores']['PAB']
    cases=[r for r in executions if r['candidate_id']==cid]
    starts=[r['time'] for r in records if r['kind']=='execution_start' and r['data']['candidate_id']==cid]
    ends=[r['time'] for r in records if r['kind']=='execution' and r['data']['candidate_id']==cid]
    decision=next(r['response'] for r in calls if r['call_id']==step+':planner')
    packet=package_map[step]
    parent_program=source(parent)
    parent_ast=ast.dump(ast.parse(parent_program),include_attributes=False)
    for edit in packet['edits']:
        replacements=[]
        for replacement in edit['exact_replacements']:
            start=parent_program.index(replacement['old'])
            replacements.append((start,start+len(replacement['old']),replacement['new']))
        edited=parent_program
        for start,end,new in sorted(replacements,reverse=True): edited=edited[:start]+new+edited[end:]
        try: classification='no_AST_change' if ast.dump(ast.parse(edited),include_attributes=False)==parent_ast else 'AST_changed'
        except SyntaxError: classification='not_syntactically_valid_alone'
        edit_semantics.append(dict(round=number,edit_id=edit['edit_id'],classification=classification,purpose=edit['purpose']))
    requests=[]
    for r in records:
        if r['kind']=='model_start' and r['data']['call_id'].startswith(step+':'):
            subsequent=next(x['data'] for x in records[r['seq']+1:] if x['kind']=='provider_response')
            requests.append(subsequent)
    prompt_by_role={role:sum(r['usage']['prompt_tokens'] for r in requests if r['role']==role and r['usage']) for role in ('planner','editor')}
    output_by_role={role:sum(r['usage']['completion_tokens'] for r in requests if r['role']==role and r['usage']) for role in ('planner','editor')}
    if score is not None: best=min(best,score)
    p_inv=inventory(source(parent)); c_inv=inventory(source(cid))
    changed=sorted(k for k in p_inv.keys()|c_inv.keys() if p_inv.get(k)!=c_inv.get(k))
    row=dict(round=number,candidate_id=cid,parent_id=parent,train_gap_pct=score,best_gap_pct=best,
        valid_cases=sum(r['valid'] for r in cases),cases=len(cases),optimal_cases=sum(r['valid'] and abs(r['fitness'])<=1e-9 for r in cases),
        mean_solve_s=mean(cases,'elapsed'),min_solve_s=min(r['elapsed'] for r in cases),max_solve_s=max(r['elapsed'] for r in cases),
        evaluation_wall_s=max(ends)-min(starts) if starts else None,new_best=event['global_best_updated'],
        planner_input_tokens=prompt_by_role['planner'],editor_input_tokens=prompt_by_role['editor'],
        planner_output_tokens=output_by_role['planner'],editor_output_tokens=output_by_role['editor'],
        planner_evidence_count=len(decision.get('evidence_ids',[])),experience_updates=len(decision.get('previous_event_update',[])),
        code_lines=len(source(cid).splitlines()),source_hash=candidates[cid]['source_hash'])
    trajectory.append(row)
    details.append(dict(**row,issue=decision.get('issue'),intents=decision.get('proposed_intents'),evidence_ids=decision.get('evidence_ids'),
        previous_event_update=decision.get('previous_event_update'),edits=[{k:e[k] for k in ('edit_id','purpose','prediction')} for e in packet['edits']],
        changed_functions=changed,joint_reason=packet['joint_reason']))

test_records=[json.loads(line) for line in (RUN/'test/results.jsonl').read_text(encoding='utf-8').splitlines()]
test_rows={r['id']:r for r in config['data_manifest']['test']}; verified=[]
for r in test_records:
    row=test_rows[r['instance_id']]
    assert sha(row['path'])==row['sha256']
    with np.load(row['path'],allow_pickle=False) as bundle: d=bundle['distance_matrix']
    route=r['solution']; n=len(d)
    assert len(route)==n and all(type(i) is int for i in route) and sorted(route)==list(range(n))
    length=math.fsum(float(d[route[i],route[(i+1)%n]]) for i in range(n))
    gap=100*(length/row['reference']-1)
    assert abs(length-r['objective'])<1e-7 and abs(gap-r['gap_pct'])<1e-8
    verified.append(dict(instance_id=r['instance_id'],n=n,gap_pct=gap,elapsed=r['elapsed'],objective=length,reference=row['reference']))

old_records=[json.loads(line) for line in (OLD/'test/results.jsonl').read_text(encoding='utf-8').splitlines()]
old_by_id={r['instance_id']:r for r in old_records}
old_config=read(OLD/'search_config.json')
paired=[]
for r in verified:
    old=old_by_id[r['instance_id']]
    paired.append(dict(instance_id=r['instance_id'],new_gap_pct=r['gap_pct'],old_gap_pct=old['gap_pct'],delta_pp=r['gap_pct']-old['gap_pct'],new_elapsed=r['elapsed'],old_elapsed=old['elapsed']))

role_cost={}
for role in ('planner','editor'):
    entries=[r for r in providers if r['role']==role]
    role_cost[role]=dict(requests=len(entries),input_tokens=sum(r['usage']['prompt_tokens'] for r in entries),output_tokens=sum(r['usage']['completion_tokens'] for r in entries),cached_input_tokens=sum(r['usage'].get('prompt_cache_hit_tokens',0) for r in entries),elapsed_s=sum(r['elapsed'] for r in entries))

gaps=[r['gap_pct'] for r in verified]; worst=sorted(verified,key=lambda r:r['gap_pct'],reverse=True)
grouped={}
for name,low,high in [('n<=100',0,100),('101<=n<=150',101,150),('n>150',151,99999)]:
    group=[r for r in verified if low<=r['n']<=high]
    grouped[name]=dict(count=len(group),mean_gap_pct=mean(group,'gap_pct'),optimal=sum(abs(r['gap_pct'])<=1e-9 for r in group),mean_elapsed_s=mean(group,'elapsed'))

parent_by_cid={r['candidate_id']:r['parent_id'] for r in trajectory}; lineage=[]; cur=result['best']['candidate_id']
while cur!='seed': lineage.append(cur); cur=parent_by_cid[cur]
lineage.append('seed'); lineage.reverse()

train_arrays={}
for row in config['data_manifest']['train']:
    assert sha(row['path'])==row['sha256']
    with np.load(row['path'],allow_pickle=False) as bundle: train_arrays[row['id']]=(bundle['distance_matrix'].copy(),row['reference'])
for record in executions:
    d,reference=train_arrays[record['instance_id']]
    route=record['solution']; n=len(d)
    assert len(route)==n and sorted(route)==list(range(n))
    length=math.fsum(float(d[route[i],route[(i+1)%n]]) for i in range(n))
    assert abs(length-record['objective'])<1e-7
    assert abs(100*(length/reference-1)-record['fitness'])<1e-8
for r in trajectory:
    measured=[e['fitness'] for e in executions if e['candidate_id']==r['candidate_id']]
    assert len(measured)==64 and abs(statistics.fmean(measured)-r['train_gap_pct'])<1e-12

case_maps={cid:{r['instance_id']:r for r in executions if r['candidate_id']==cid} for cid in ('step_5:PAB','step_7:PAB')}
equal_step5_step7=sum(abs(case_maps['step_5:PAB'][key]['objective']-case_maps['step_7:PAB'][key]['objective'])<1e-10 for key in case_maps['step_5:PAB'])
freeze=read(RUN/'test/freeze.json')
assert freeze['search_journal_hash']==sha(RUN/'search/facts.jsonl')
assert freeze['source_hash']==sha(RUN/'search/best_solver.py')==result['best']['source_hash']
assert all(sha(p)==h for p,h in ((Path(k),v) for k,v in before.items()))

summary=dict(verification_status='ANALYZED; stored paths and scores independently recomputed, no solver rerun',
    run=str(RUN),config={k:config.get(k) for k in ('model','max_iterations','evaluation_workers','solver_time_limit_s','evaluation_policy','diagnostic_run')},
    completed_iterations=result['completed_iterations'],training_execution_count=len(executions),training_valid=sum(r['valid'] for r in executions),unique_generated_sources=len({r['source_hash'] for r in trajectory}),
    selected_candidate=result['best']['candidate_id'],selected_round=next(r['round'] for r in trajectory if r['candidate_id']==result['best']['candidate_id']),best_lineage=lineage,
    first_train_gap_pct=trajectory[0]['train_gap_pct'],selected_train_gap_pct=result['best']['fitness'],relative_training_gap_reduction_pct=100*(1-result['best']['fitness']/trajectory[0]['train_gap_pct']),
    new_best_rounds=[r['round'] for r in trajectory if r['new_best']],
    test=dict(count=len(gaps),mean_gap_pct=statistics.fmean(gaps),median_gap_pct=statistics.median(gaps),optimal_count=sum(abs(g)<=1e-9 for g in gaps),max_gap_pct=max(gaps),mean_elapsed_s=mean(verified,'elapsed'),min_elapsed_s=min(r['elapsed'] for r in verified),max_elapsed_s=max(r['elapsed'] for r in verified),worst=worst[:8],groups=grouped,
              top3_positive_gap_share=sum(r['gap_pct'] for r in worst[:3])/sum(gaps)),
    comparison_previous_single=dict(old_mean_gap_pct=mean(old_records,'gap_pct'),new_mean_gap_pct=statistics.fmean(gaps),delta_pp=statistics.fmean(gaps)-mean(old_records,'gap_pct'),
        wins=sum(r['delta_pp']<-1e-9 for r in paired),ties=sum(abs(r['delta_pp'])<=1e-9 for r in paired),losses=sum(r['delta_pp']>1e-9 for r in paired),
        old_mean_elapsed_s=mean(old_records,'elapsed'),new_mean_elapsed_s=mean(verified,'elapsed'),
        old_optimal_count=sum(abs(r['gap_pct'])<=1e-9 for r in old_records),
        protocol_match={k:config.get(k)==old_config.get(k) for k in ('model_snapshot','model_sampling','solver_time_limit_s','evaluation_workers','evaluation_seed_manifest')},
        same_test_manifest=config['data_manifest']['test']==old_config['data_manifest']['test'],
        attribution='Different independent generation runs; not a controlled 1-versus-10-round ablation',paired=paired),
    costs=dict(**result['resource_usage'],by_role=role_cost,billing=read(RUN/'billing_summary.json')),
    integrity=dict(original_files_unchanged=True,source_matches_frozen_test=True,test_scores_independently_recomputed=True,training_scores_independently_recomputed=len(executions)),
    edit_semantics=edit_semantics,round6_vs_round8_equal_objectives=equal_step5_step7,
    actions=dict(collections.Counter(r['action'] for r in rows('action_complete'))),experience_revisions=len(rows('card_revision')),
    failures=len(rows('failure')),transport_retries=len(rows('transport_retry')),format_failures=len(rows('model_validation_failure')),package_failures=len(rows('package_failure')))

write(OUT/'summary.json',summary); write(OUT/'trajectory_detail.json',details)
with (OUT/'rounds.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(trajectory[0])); writer.writeheader(); writer.writerows(trajectory)
with (OUT/'test_instances.csv').open('w',encoding='utf-8-sig',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(verified[0])); writer.writeheader(); writer.writerows(verified)
print(json.dumps({k:v for k,v in summary.items() if k not in ('comparison_previous_single','edit_semantics')},ensure_ascii=False,indent=2))
print('ROUNDS')
for r in trajectory: print(json.dumps(r,ensure_ascii=False))
print('PREVIOUS_COMPARISON')
print(json.dumps({k:v for k,v in summary['comparison_previous_single'].items() if k!='paired'},ensure_ascii=False,indent=2))
print('NONBEHAVIORAL_EDITS',[(r['round'],r['edit_id']) for r in edit_semantics if r['classification']=='no_AST_change'])
