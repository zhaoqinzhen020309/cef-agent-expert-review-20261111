"""User-requested snapshot benchmark; never resumes or finishes the search."""
import hashlib,json,statistics,sys,time
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.data import audit_test,TSPLIB_METRIC
from cef.parallel import completed_tasks
from cef.runner import Runner
from cef.tasks import TaskAdapter
from cef.store import canonical

RUN=ROOT/'experiments/cef_manual_rounds/tsp_s2025_20261110_004744_291083'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
config=json.loads((RUN/'search_config.json').read_text(encoding='utf-8'))
test=json.loads((RUN/'test_config.json').read_text(encoding='utf-8'))
journal=RUN/'search/facts.jsonl';journal_hash=sha(journal)
events=[json.loads(line) for line in journal.read_text(encoding='utf-8').splitlines()]
candidates=[event['data'] for event in events if event['kind']=='candidate']
assert len(candidates)==1 and candidates[0]['candidate_id']=='warm_start'
assert not any(e['kind']=='round_complete' for e in events)
candidate=candidates[0];path=Path(candidate['source_path'])
assert sha(path)==candidate['source_hash']==config['warm_start_receipt']['sha256']
source=path.read_text(encoding='utf-8');assert hashlib.sha256(source.encode()).hexdigest()==candidate['source_hash']
rows=test['instances'];audit_test('tsp',rows)
assert len(rows)==29 and test['test_repeats']==1
assert all(row['evaluation_metric']==TSPLIB_METRIC for row in rows)
output=RUN/('starting_solver_tsplib29_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));output.mkdir()
freeze=dict(purpose='initial solver snapshot, not a generated algorithm from this incomplete round',
    candidate=candidate,source_hash=candidate['source_hash'],source_run=str(RUN),completed_rounds=0,
    evaluation_metric=TSPLIB_METRIC,benchmark=rows,seeds=test['evaluation_seeds'],
    solver_time_limit_s=config['solver_time_limit_s'],workers=config['evaluation_workers'],
    memory_mb=config.get('memory_mb',1024),test_repeats=1,search_journal_hash=journal_hash,
    evaluator_sha256=sha(__file__),runner_sha256=sha(ROOT/'cef/runner.py'),worker_sha256=sha(ROOT/'cef/worker.py'))
(output/'freeze.json').write_text(canonical(freeze),encoding='utf-8',newline='\n')
(output/'solver.py').write_text(source,encoding='utf-8',newline='\n')
adapter=TaskAdapter('tsp');runner=Runner(config['solver_time_limit_s'],config.get('memory_mb',1024))
def work(row):
    instance=adapter.load(row);seed=test['evaluation_seeds'][row['id']+':0']
    result=runner.case(source,adapter,instance,seed)
    result.update(instance_id=row['id'],reference=row['reference'],seed=seed,evaluation_metric=TSPLIB_METRIC)
    result['gap_pct']=100*(result['objective']/row['reference']-1) if result['valid'] else None
    return result
print('Output:',output,flush=True)
print('Starting solver only | TSPLIB29 | workers='+str(config['evaluation_workers'])+' | 60s per case',flush=True)
records=[];started=time.monotonic()
for row,result in completed_tasks(rows,work,config['evaluation_workers']):
    records.append(result)
    with (output/'results.jsonl').open('a',encoding='utf-8',newline='\n') as stream:stream.write(canonical(result)+'\n')
    print(f'{len(records)}/29 | {row["id"]} | valid={result["valid"]} | gap={result["gap_pct"]} | elapsed={time.monotonic()-started:.0f}s',flush=True)
rank={row['id']:i for i,row in enumerate(rows)};records.sort(key=lambda r:rank[r['instance_id']])
unchanged=sha(journal)==journal_hash
summary=dict(valid=all(r['valid'] for r in records),count=len(records),valid_count=sum(r['valid'] for r in records),
    mean_gap_pct=statistics.fmean(r['gap_pct'] for r in records) if all(r['valid'] for r in records) else None,
    evaluation_metric=TSPLIB_METRIC,source_hash=candidate['source_hash'],candidate_id='warm_start',
    generated_in_this_run=False,search_unchanged=unchanged,model_requests=0,wallclock_s=time.monotonic()-started,
    cases=[{key:r.get(key) for key in ('instance_id','valid','objective','reference','gap_pct','elapsed','error')} for r in records])
(output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8',newline='\n')
assert unchanged,'search journal changed during snapshot evaluation'
print('Completed:',json.dumps({k:v for k,v in summary.items() if k!='cases'}),flush=True)
