"""External per-round monitoring. Never contributes to Agent inputs or selection."""
import csv,json,statistics,time
from itertools import takewhile
from pathlib import Path
from .data import audit_test
from .patch import digest
from .store import canonical,durable_mkdir
from .runner import Runner
from .tasks import TaskAdapter
from .parallel import completed_tasks
from .task_tools import _atomic

def load_snapshot_result(output):
    """Verify and read a completed round benchmark without creating any files."""
    output=Path(output)
    identity=json.loads((output/'freeze.json').read_text(encoding='utf-8'))
    result=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    source_hash=digest((output/'solver.py').read_bytes().decode('utf-8'))
    if (source_hash!=identity['source_hash'] or result.get('source_hash')!=source_hash or
            result.get('count')!=len(identity['benchmark'])*identity['repeats'] or
            result.get('evaluation_metric')!=identity['benchmark'][0].get('evaluation_metric')):
        raise ValueError('cached benchmark result identity changed')
    return result


def evaluate_snapshot(source,config,test,output,*,stop_requested=None,retry_interrupted=False,tsplib_subset=None,
                      runtime_workers=False,stage3=None):
    output=Path(output)
    audit_options = {} if tsplib_subset is None else {'tsplib_subset': tsplib_subset}
    audit_test('tsp', test['instances'], **audit_options)
    identity=dict(source_hash=digest(source),benchmark=test['instances'],seeds=test['evaluation_seeds'],
        repeats=test['test_repeats'],seconds=config['solver_time_limit_s'],workers=config['evaluation_workers'],
        memory_mb=config.get('memory_mb',1024),purpose='external monitoring only; not Agent feedback or training selection')
    if stage3 is not None:identity['stage3_sandbox']=stage3
    if stage3 is not None:durable_mkdir(output)
    else:output.mkdir(parents=True,exist_ok=True)
    freeze=output/'freeze.json'
    code=output/'solver.py'
    if freeze.exists():
        saved = json.loads(freeze.read_text(encoding='utf-8'))
        if runtime_workers:
            saved = dict(saved, workers=identity['workers'])
        if saved != identity:
            raise ValueError('round benchmark identity changed')
    if code.exists():
        if digest(code.read_bytes().decode('utf-8'))!=identity['source_hash']:
            raise ValueError('round benchmark source changed')
    else:_atomic(code,source,durable=stage3 is not None)
    if not freeze.exists():_atomic(freeze,canonical(identity),durable=stage3 is not None)
    summary=output/'summary.json'
    if summary.exists():
        try:
            return load_snapshot_result(output)
        except (UnicodeError,json.JSONDecodeError):
            if stage3 is None or not retry_interrupted:raise
            summary.rename(summary.with_name(f'{summary.name}.interrupted.{time.time_ns()}.bin'))
    adapter=TaskAdapter('tsp');runner=Runner(identity['seconds'],identity['memory_mb'],stage3=stage3)
    jobs=[(row,repeat) for repeat in range(identity['repeats']) for row in test['instances']]
    records=[];pending=[]
    for row,repeat in jobs:
        key=f'{row["id"]}_{repeat}';path=output/(key+'.json')
        if path.exists():
            try:
                cached=json.loads(path.read_text(encoding='utf-8'))
            except (UnicodeError,json.JSONDecodeError):
                if stage3 is None or not retry_interrupted:raise
                path.rename(path.with_name(f'{path.name}.interrupted.{time.time_ns()}.bin'))
            else:
                if stage3 is not None:
                    seed=identity['seeds'][row['id']+':'+str(repeat)]
                    if (cached.get('instance_id'),cached.get('repeat'),cached.get('seed'),cached.get('reference'))!=(
                            row['id'],repeat,seed,row['reference']):
                        raise ValueError('cached benchmark case identity changed: '+key)
                records.append(cached)
                continue
        if (output/(key+'.started')).exists() and not retry_interrupted:
            raise RuntimeError('benchmark case outcome unknown: '+key)
        pending.append((row,repeat))
    def work(item):
        row,repeat=item;key=f'{row["id"]}_{repeat}'
        started=output/(key+'.started')
        if started.exists():
            started.rename(started.with_name(f'{started.name}.interrupted.{time.time_ns()}'))
        started.write_text('started',encoding='utf-8')
        result=runner.case(source,adapter,adapter.load(row),identity['seeds'][row['id']+':'+str(repeat)])
        result.update(instance_id=row['id'],repeat=repeat,reference=row['reference'])
        result['gap_pct']=100*(result['objective']/row['reference']-1) if result['valid'] else None
        _atomic(output/(key+'.json'),canonical(result),durable=stage3 is not None)
        return result
    waiting=pending if stop_requested is None else takewhile(lambda _: not stop_requested(),pending)
    for item,result in completed_tasks(waiting,work,identity['workers']):
        records.append(result)
        print(f'Round TSPLIB | {len(records)}/{len(jobs)} | {result["instance_id"]} | valid={result["valid"]}',flush=True)
    if len(records)<len(jobs) and stop_requested is not None and stop_requested():
        return None
    records.sort(key=lambda r:(r['repeat'],r['instance_id']))
    valid=len(records)==len(jobs) and all(r['valid'] for r in records)
    result=dict(valid=valid,count=len(records),mean_gap_pct=statistics.fmean(r['gap_pct'] for r in records) if valid else None,
        source_hash=identity['source_hash'],evaluation_metric=test['instances'][0].get('evaluation_metric'),
        scope='external monitoring; not used for search decisions',cases=records)
    _atomic(summary,canonical(result),durable=stage3 is not None)
    return result

def monitor_round(engine,config,test,folder):
    count=len(engine.archive.of('round_complete'))
    if not count or engine.training_epoch!=count or engine.completed_iterations()!=count:return None
    requests=engine.archive.of('manual_step_requested')
    if requests and requests[-1]['target_round']>count:return None
    best=engine.best();source=engine.archive.read_source(best['source_hash'])
    result=evaluate_snapshot(source,config,test,Path(folder)/'round_benchmarks'/f'{count:03d}')
    gap=result['mean_gap_pct']
    print(f'Round {count} | TSPLIB_gap={gap:.6f}%' if gap is not None else f'Round {count} | TSPLIB invalid; see saved case errors',flush=True)
    return result
