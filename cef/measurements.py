"""One durable solver observation shared by data design and formal selection."""
import copy
from pathlib import Path
import threading
import uuid
import platform
import sys

from .patch import digest
from .store import Archive, canonical
from .parallel import completed_tasks


def execution_binding(instance,contract):
    hidden={'training_baseline'}
    if contract.get('training_protocol')=='relative_baseline_dynamic_v1':hidden.add('reference')
    return {k:v for k,v in instance.items() if k not in hidden}


def observation_key(source, instance, seed, contract):
    instance=execution_binding(instance,contract)
    return digest(canonical(dict(source_hash=digest(source),instance=instance,seed=seed,contract=contract)))


class SharedMeasurements:
    def __init__(self, root):
        self.archive=Archive(root)
        self._lock=threading.RLock()
        self._keys={}

    def obtain(self, key, identity, execute, observation_mode='reuse'):
        if observation_mode not in ('reuse','repeat'):raise ValueError('observation_mode must be reuse or repeat')
        with self._lock:
            lock=self._keys.setdefault(key,threading.RLock())
        with lock:
            previous=[r for r in self.archive.of('observation') if r['key']==key]
            completed={r.get('observation_id',key) for r in previous}
            if any(r['key']==key and r.get('observation_id',key) not in completed for r in self.archive.of('observation_start')):
                raise RuntimeError('unfinished shared observation; result unknown; no automatic rerun')
            if previous and observation_mode=='reuse':
                saved=previous[0]
                if saved['identity']!=identity or digest(canonical(saved['record']))!=saved['record_hash']:
                    raise ValueError('shared observation identity or content changed')
                record=copy.deepcopy(saved['record'])
                record.setdefault('observation_id',saved.get('observation_id',key))
                return record,True
            observation_id=key if not previous else key+':'+uuid.uuid4().hex
            self.archive.add('observation_start',dict(key=key,identity=identity,observation_id=observation_id,request_mode=observation_mode))
            record=execute()
            record=dict(record,observation_id=observation_id)
            self.archive.add('observation',dict(key=key,identity=identity,record=record,
                observation_id=observation_id,primary=not previous,record_hash=digest(canonical(record))))
            return copy.deepcopy(record),False

    def contract(self, engine):
        from .config import file_hash
        import numpy as np
        files=('runner.py','worker.py','tasks.py','patch.py','measurements.py')
        contract=dict(version='cef_solver_observation_v1',task=engine.config['task'],
            score='100*(objective/reference-1)' if engine.config['task'] in ('tsp','cvrp') else 'makespan',
            seconds=engine.config['solver_time_limit_s'],memory_mb=engine.config.get('memory_mb',1024),
            workers=engine.workers,threads=1,scheduling='solver_only',
            trace=bool(engine.research),trace_policy=engine.config.get('trace_policy',{}) if engine.research else {},
            environment=engine.config.get('environment_manifest'),
            runtime=dict(executable=sys.executable,python=sys.version,platform=platform.platform(),numpy=np.__version__),
            implementation={name:file_hash(Path(__file__).with_name(name)) for name in files})
        if engine.config.get('low_power_debug'):
            contract['low_power_debug']=copy.deepcopy(engine.config['low_power_debug'])
        if engine.config.get('training_protocol')=='relative_baseline_dynamic_v1':
            contract.update(training_protocol=engine.config['training_protocol'],score='measured tour; caller binds immutable baseline score')
        return contract

    def execute_case(self, engine, source, instance, seed, *, active_parallel_cases,
                     runner=None, adapter=None, research_request='formal', on_started=None,
                     observation_mode='reuse'):
        """One immutable execution, usable by research and formal evaluation alike."""
        runner=runner or engine.runner;adapter=adapter or engine.adapter
        if research_request=='formal':
            research_request=dict(kind='trace',trace_policy=engine.config.get('trace_policy',{})) if engine.research else None
        contract=self.contract(engine)
        contract.update(seconds=runner.limit,memory_mb=runner.memory_mb,
            trace=research_request is not None,
            trace_policy=research_request.get('trace_policy',{}) if research_request else {})
        live=research_request is not None and research_request.get('kind')=='progress'
        if engine.config.get('measured_research_loop_v1') or live:
            contract['active_parallel_cases']=active_parallel_cases
        if research_request is not None and research_request.get('kind')!='trace':
            contract['initial_conditions']=copy.deepcopy(research_request)
        if live:
            from .config import file_hash
            from .solver_progress import PROTOCOL
            contract['progress_protocol']=PROTOCOL
            contract['implementation']['solver_progress.py']=file_hash(Path(__file__).with_name('solver_progress.py'))
        binding=execution_binding(instance,contract)
        identity=dict(source_hash=digest(source),instance_hash=digest(canonical(binding)),seed=seed,contract=contract)
        key=observation_key(source,binding,seed,contract)
        def execute():
            return runner.case(source,adapter,instance,seed,on_started=on_started,research_request=research_request)
        record,reused=self.obtain(key,identity,execute,observation_mode)
        # The cached fact is the measured tour. Bind fitness to this caller's
        # independently verified reference/baseline; never select by its score.
        if record.get('valid') and 'solution' in record and ('training_baseline' in instance or
                contract.get('training_protocol')=='relative_baseline_dynamic_v1'):
            objective,fitness=adapter.score(instance,record['solution'])
            if objective!=record['objective']:raise ValueError('shared observation objective changed')
            record.update(objective=objective,fitness=fitness)
        record['reused_observation']=reused
        return record,reused

    def execute_batch(self, engine, jobs, reservation, purpose):
        jobs=list(jobs)
        sources={cid:engine.archive.read_source(c['source_hash']) for cid,c in engine.candidates().items()}
        def prepare():
            for cid,row,eid,order in jobs:
                source=sources[cid];instance=engine.adapter.load(row)
                seed=engine.config['evaluation_seed_manifest'][row['id']]
                yield cid,row,eid,order,source,instance,seed
        def work(item):
            cid,row,eid,order,source,instance,seed=item
            return self.execute_case(engine,source,instance,seed,active_parallel_cases=min(engine.workers,len(jobs)),
                on_started=lambda:engine.ledger.start_case(eid,reservation,cid))
        for item,(record,reused) in completed_tasks(prepare(),work,engine.workers):
            cid,row,eid,order,source,instance,seed=item
            record.update(execution_id=eid,candidate_id=cid,instance_id=row['id'],seed=seed,
                config_hash=engine.eval_hash,group=engine.adapter.group(instance),purpose=purpose,order=order,
                reused_observation=reused)
            if reused:record['wallclock_s']=0.
            if engine.augmented:record['training_group']=row.get('training_group','original')
            engine.archive.add('execution',record)
            # Calibration occurs before the new epoch exists. Its trace is kept
            # in the observation and captured only by the formal epoch view.
            if engine.research and purpose=='evaluation':engine.research.capture(cid,row,record)
            yield record
