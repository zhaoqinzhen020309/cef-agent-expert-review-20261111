"""User-requested late-return diagnostic; immutable solver and original test retained."""
import concurrent.futures,hashlib,json,os,statistics,subprocess,sys,time
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.tasks import TaskAdapter
from cef.patch import check_source
from cef.store import canonical
from cef.data import audit_test
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606'
OUT=RUN/('test_late_return_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
OUT.mkdir()
freeze=json.loads((RUN/'test/freeze.json').read_text(encoding='utf-8'))
source=(RUN/'search/best_solver.py').read_text(encoding='utf-8')
assert hashlib.sha256(source.encode()).hexdigest()==freeze['source_hash']
check_source(source);audit_test('tsp',freeze['benchmark'])
original=[json.loads(s) for s in (RUN/'test/results.jsonl').read_text(encoding='utf-8').splitlines()]
assert len(original)==29 and len({r['instance_id'] for r in original})==29
failed={r['instance_id']:r for r in original if not r['valid']}
adapter=TaskAdapter('tsp')
manifest=dict(diagnostic_only=True,source_hash=freeze['source_hash'],requested_solver_limit_s=60,
              external_worker_timeout_s=600,workers=5,reused_valid_cases=24,retested=list(failed),
              metric=freeze['evaluation_metric'],original_test=str(RUN/'test'),
              policy='Only failed cases rerun; original legal answers reused. Late results are not original 60-second benchmark results.')
(OUT/'freeze.json').write_text(canonical(manifest),encoding='utf-8',newline='\n')
print('Diagnostic output:',OUT,flush=True)
def work(row):
    from agent_ahd.core.windows_job import WindowsJob
    instance=adapter.load(row);seed=freeze['seeds'][row['id']+':0']
    env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','PASSWORD','PROXY'))}
    env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED=str(seed),PYTHONDONTWRITEBYTECODE='1')
    started=time.monotonic();process=None;job=None
    record=dict(instance_id=row['id'],source_hash=freeze['source_hash'],seed=seed,repeat=0,
                reference=row['reference'],valid=False,error=None,objective=None,gap_pct=None,
                requested_solver_limit_s=60,external_worker_timeout_s=600,reused=False)
    try:
        process=subprocess.Popen([sys.executable,'-I','-u',str(ROOT/'cef/worker.py')],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',env=env,cwd=OUT)
        job=WindowsJob.create();job.assign_pid(process.pid)
        payload=json.dumps(dict(source=source,instance=instance,limit=60,seed=seed))
        future=concurrent.futures.ThreadPoolExecutor(max_workers=1)
        pending=future.submit(process.communicate,input=payload+'\nGO\n',timeout=600)
        try:
            while True:
                try:stdout,stderr=pending.result(timeout=30);break
                except concurrent.futures.TimeoutError:
                    print(f'Late test {row["id"]} | running {time.monotonic()-started:.0f}s',flush=True)
        finally:future.shutdown(wait=False)
        (OUT/(row['id']+'.stdout.json')).write_text(stdout,encoding='utf-8',newline='\n')
        (OUT/(row['id']+'.stderr.log')).write_text(stderr,encoding='utf-8',newline='\n')
        ready,separator,answer=stdout.partition('\n')
        if ready.strip()!='READY' or not separator:raise RuntimeError('worker failed to initialize: '+stderr[-1000:])
        result=json.loads(answer)
        if result.get('error'):raise RuntimeError(result['error'])
        objective=adapter.objective(instance,result['answer']['solution'])
        record.update(valid=True,objective=objective,solution=result['answer']['solution'],
                      gap_pct=100*(objective/row['reference']-1),elapsed=result['elapsed'],
                      cpu_seconds=result.get('cpu_seconds'),late_return=result['elapsed']>60)
    except Exception as error:record['error']=type(error).__name__+': '+str(error)
    finally:
        if job:job.terminate_and_wait(timeout_sec=2);job.close()
        if process:
            if process.poll() is None:process.kill();process.wait()
            for pipe in (process.stdin,process.stdout,process.stderr):
                if pipe and not pipe.closed:pipe.close()
    record['wallclock_s']=time.monotonic()-started
    print('Late test',row['id'],{k:record.get(k) for k in ('valid','elapsed','gap_pct','error')},flush=True)
    return record
rows=[r for r in freeze['benchmark'] if r['id'] in failed]
scores={r['instance_id']:dict(r,reused=True) for r in original if r['valid']}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    for record in pool.map(work,rows):
        scores[record['instance_id']]=record
        with (OUT/'retest_results.jsonl').open('a',encoding='utf-8',newline='\n') as stream:stream.write(canonical(record)+'\n')
ordered=[scores[r['id']] for r in freeze['benchmark']]
valid=all(r['valid'] for r in ordered)
summary=dict(manifest,valid=valid,count=len(ordered),mean_gap_pct=statistics.fmean(r['gap_pct'] for r in ordered) if valid else None)
(OUT/'results.json').write_text(json.dumps(ordered,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
(OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print('SUMMARY',json.dumps(summary),flush=True)
