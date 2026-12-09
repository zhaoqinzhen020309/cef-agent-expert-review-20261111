"""Reference-free, source-bound data probes. Failed execution has no difficulty."""
import json
import math
import statistics
import time
import uuid
from pathlib import Path

import numpy as np

from .patch import digest
from .store import Archive,canonical
from .parallel import completed_tasks
from .stable_selection import ObjectiveAdapter


def paired_summary(rows,sources,*,balanced=False,horizon=False):
    a,b=sources
    valid=bool(rows) and all(all(isinstance(r['objectives'].get(s),(int,float)) and
        math.isfinite(r['objectives'][s]) and r['objectives'][s]>0 for s in sources) for r in rows)
    if not valid:return dict(valid=False,directions=0,mean_abs_log_ratio=None,cases=rows)
    by_id={}
    for r in rows:by_id.setdefault(r['id'],[]).append(math.log(r['objectives'][a]/r['objectives'][b]))
    unstable=sum(any(m< -1e-12 for m in values) and any(m>1e-12 for m in values) for values in by_id.values())
    margins=[statistics.fmean(values) for values in by_id.values()
        if not (any(m< -1e-12 for m in values) and any(m>1e-12 for m in values))]
    left=sum(m < -1e-12 for m in margins);right=sum(m > 1e-12 for m in margins)
    report=dict(valid=True,directions=int(left>0)+int(right>0),a_better=left,b_better=right,
        ties=len(margins)-left-right,unstable_instances=unstable,
        mean_abs_log_ratio=statistics.fmean(abs(m) for m in margins) if margins else 0.,
        sources=sources,cases=rows,metric='paired_log_length_ratio',
        scope='Observed complete-program differences, not optimality gap or component attribution')

    if balanced:
        from .v12_panel import QUOTAS
        sizes={r['id']: r['n_cities'] for r in rows}
        stable={key:statistics.fmean(values) for key,values in by_id.items()
                if not (min(values)< -1e-12 and max(values)>1e-12)}
        observed={n:[m for key,m in stable.items() if sizes[key]==n] for n in QUOTAS}
        scores={n:statistics.fmean(abs(m) for m in values) for n,values in observed.items() if values}
        score=statistics.fmean(scores.values()) if len(scores)==len(QUOTAS) else None
        signed=statistics.fmean(statistics.fmean(v) for v in observed.values()) if score is not None else None
        report.update(size_abs_log_ratios={str(n):value for n,value in scores.items()},
                      scale_balanced_abs_log_ratio=score, scale_balanced_log_ratio=signed,
                      mode='self_horizon' if horizon else 'solver_witness',
                      admissible=score is not None and
                          (left>right and signed< -1e-6 if horizon else left>0 and right>0))
    return report


def comparison_sources(engine,parent,program=None):
    different=[c for c in engine.candidates().values() if c['source_hash']!=parent['source_hash']
        and any(m['candidate_id']==c['candidate_id'] and m['valid'] for m in engine.archive.of('measurement'))]
    if engine.config.get('tsp_v12'):
        seed=engine.config.get('relative_baseline_source',{}).get('sha256')
        evolved=[c for c in different if c['source_hash']!=seed and
                 not (seed is None and c['candidate_id']=='warm_start')]
        # Candidate registration order is experimental chronology. Prefer the
        # most recent legally measured distinct evolved program.
        return [parent['source_hash'], evolved[-1]['source_hash'] if evolved else parent['source_hash']]
    if engine.config.get('training_protocol')=='relative_baseline_dynamic_v1':
        from .config import file_hash
        for binding in engine.config.get('historical_comparison_sources',[]):
            if file_hash(binding['path'])!=binding['sha256']:raise ValueError('historical comparison source changed')
            source=Path(binding['path']).read_text(encoding='utf-8-sig')
            h=engine.archive.source(source)
            if h!=parent['source_hash'] and all(c['source_hash']!=h for c in different):
                different.append(dict(candidate_id='lineage_source:'+h,source_hash=h,
                    source_origin='explicit historical code only; scores not imported'))
    if program is not None:
        from .research_policy import ResearchProgramError
        started=time.monotonic()
        try:chosen=program.invoke('select_sources',parent['source_hash'],different,engine.archive.of('data_round_complete'))
        finally:engine.ledger.charge('analysis_seconds',time.monotonic()-started,phase='data_policy_source_selection')
        allowed={c['source_hash'] for c in different}
        if chosen==[]:return []
        if (not isinstance(chosen,list) or len(chosen)!=2 or chosen[0]!=parent['source_hash']
                or chosen[1] not in allowed):raise ResearchProgramError('select_sources must return current plus a distinct measured source, or []')
        return chosen
    if not different:return []
    witness=different[-1]
    return [parent['source_hash'],witness['source_hash']]


def measure_rules(engine,rules,plan,indices,root,settings,sources,solver_seeds,*,include_geometry=False,panel_rows=None):
    from .instance_design import generate_coordinates,validate_coordinates
    from .integrated_data import generator_geometry
    from .recipes import city_count
    from .tool_agents import coordinate_receipt
    from .task_tools import _atomic
    balanced=bool(settings.get('tsp_v12'))
    if len(sources)!=2 or (not balanced and len(set(sources))!=2):
        raise ValueError('two measured witness sides required')
    horizon=sources[0]==sources[1]
    labels=['long','short'] if horizon else sources
    from .runner import Runner
    runners={labels[0]:engine.runner,labels[1]:engine.runner}
    if horizon:
        from .v12_panel import SHORT_FRACTION
        runners['short']=Runner(engine.runner.limit*SHORT_FRACTION,engine.runner.memory_mb,
            low_power_debug=engine.config.get('low_power_debug'))
    if not solver_seeds or any(type(seed)is not int or not 0<=seed<2**32 for seed in solver_seeds):raise ValueError('explicit solver seeds required')
    versions={r['version']:r for r in rules};cases=[];geometry={}
    if panel_rows is not None:
        for row in panel_rows:
            instance=engine.adapter.load(row)
            instance.pop('training_baseline',None)
            instance.pop('reference',None)
            cases.append((dict(row,instance_seed=row['generator_seed']),instance))
    for i in sorted(indices) if panel_rows is None else ():
        item=plan[i];n=city_count(item,settings['n_cities']);rule=versions[item['rule_version']]
        path,identity=coordinate_receipt(root,item,n)
        if path.exists():
            saved=json.loads(path.read_text(encoding='utf-8'))
            if saved['identity']!=identity:raise ValueError('paired generator identity changed')
            points=saved['coordinates']
        else:
            started=time.monotonic()
            def generate():
                eid=uuid.uuid4().hex
                engine.archive.add('experimental_generation_start',dict(experiment_id=eid,seed=item['instance_seed']))
                error=None
                try:return generate_coordinates(rule['source'],rule['parameters'],n,item['instance_seed'],settings['generator_seconds'])
                except Exception as exc:
                    error=type(exc).__name__+': '+str(exc);raise
                finally:engine.archive.add('experimental_generation',dict(experiment_id=eid,seed=item['instance_seed'],error=error))
            try:
                points=generate()
                replay=generate()
            finally:engine.ledger.charge('analysis_seconds',time.monotonic()-started,phase='paired_data_generation')
            if points!=replay:raise ValueError('paired generator is not reproducible')
            _atomic(path,canonical(dict(identity=identity,coordinates=points)))
        xy = validate_coordinates(points, n)
        matrix = np.linalg.norm(xy[:, None] - xy[None, :], axis=2)
        instance = dict(distance_matrix=matrix.tolist())
        if include_geometry:
            geometry[item['id']] = generator_geometry(xy, matrix)
            if balanced:
                from .v12_panel import topology
                geometry[item['id']].update(topology(xy,matrix))
        engine.validate_private_overlap([dict(instance=instance)])
        if engine.selector is not None:engine.selector.validate_training([dict(instance=instance)])
        cases.append((item,instance))
    archive=Archive(engine.archive.root/'paired_data_cache');done={r['key']:r for r in archive.of('execution')}
    contract=dict(seconds=engine.runner.limit,memory_mb=engine.runner.memory_mb,workers=engine.workers,
        runner=digest(Path(__file__).with_name('runner.py').read_text(encoding='utf-8')),
        active_parallel_slots=min(engine.workers,len(cases)*len(solver_seeds)*len(sources)),
        environment=engine.config.get('environment_manifest'))
    relative=engine.config.get('training_protocol')=='relative_baseline_dynamic_v1'
    if relative:
        contract=engine.shared_measurements.contract(engine)
        contract['active_parallel_cases']=min(engine.workers,len(cases)*len(solver_seeds)*len(sources))
    inputs=[]
    for item,instance in cases:
        for seed in solver_seeds:
            for label,source in zip(labels,sources):
                side_contract=dict(contract,seconds=runners[label].limit)
                key=digest(canonical(dict(source=source,instance=instance,seed=seed,contract=side_contract)))
                inputs.append((item,instance,seed,source,label,key))
    pending=[];queued=set()
    for job in inputs:
        if job[-1] in done or job[-1] in queued:continue
        if any(r['key']==job[-1] for r in archive.of('start')):raise RuntimeError('paired data execution outcome unknown; records retained')
        pending.append(job)
        queued.add(job[-1])
    def execute(job):
        item,instance,seed,source,label,key=job
        runner=runners[label]
        def launched():
            archive.add('start',dict(key=key))
            engine.archive.add('experimental_case_start',dict(experiment_id=key,id=item['id'],seed=seed))
        code=engine.archive.read_source(source)
        if relative:
            rec,reused=engine.shared_measurements.execute_case(engine,code,instance,seed,
                adapter=ObjectiveAdapter(engine.adapter),active_parallel_cases=contract['active_parallel_cases'],
                runner=runner,on_started=launched)
        else:
            rec=engine.runner.case(code,ObjectiveAdapter(engine.adapter),instance,seed,on_started=launched)
            reused=False
        if not reused:engine.ledger.charge('analysis_seconds',rec.get('wallclock_s',0),phase='paired_data')
        engine.archive.add('experimental_execution',dict(experiment_id=key,id=item['id'],source_hash=source,
            conditions=dict(contract,seconds=runner.limit,purpose='reference-free paired data probe'),**rec))
        return dict(key=key,**rec)
    for job,record in completed_tasks(pending,execute,engine.workers):
        archive.add('execution',record);done[record['key']]=record
    rows=[]
    for item,instance in cases:
        for seed in solver_seeds:
            values={label:done[digest(canonical(dict(source=source,instance=instance,seed=seed,
                      contract=dict(contract,seconds=runners[label].limit))))]
                    for label,source in zip(labels,sources)}
            rows.append(dict(id=item['id'],solver_seed=seed,generator_seed=item['instance_seed'],
                n_cities=len(instance['distance_matrix']),rule_name=item['rule_name'],
                objectives={s:r['objective'] if r['valid'] else None for s,r in values.items()},
                errors={s:r.get('error') for s,r in values.items()}))
            if include_geometry:
                rows[-1]['geometry'] = geometry[item['id']]
    report=paired_summary(rows,labels,balanced=balanced,horizon=horizon)
    report['conditions']=dict(contract,solver_seeds=list(solver_seeds),reference_computed=False)
    if balanced:
        report['conditions']['witnesses']=[dict(side=label,source_hash=source,seconds=runners[label].limit)
                                          for label,source in zip(labels,sources)]
    return report
