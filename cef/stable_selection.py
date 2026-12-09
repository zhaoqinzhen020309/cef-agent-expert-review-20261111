"""Private synthetic panel; one continuing solver, immutable baseline normalization."""
import math
import json
import statistics
from pathlib import Path

import numpy as np

from .store import Archive,canonical
from .patch import digest
from .task_tools import _atomic
from .runner import Runner
from .parallel import completed_tasks


METRIC='mean_relative_length_to_fixed_baseline_pct'


def validate_spec(spec):
    if not isinstance(spec,dict) or spec.get('protocol')!='synthetic_stable_selection_v1':
        raise ValueError('synthetic selection protocol required')
    if not isinstance(spec.get('baseline_source'),str) or not spec['baseline_source'].strip():
        raise ValueError('selection requires an explicit fixed baseline source')
    for key in ('seed','solver_seed'):
        if key in spec and (type(spec[key])is not int or not 0<=spec[key]<2**32):raise ValueError('selection seeds must be uint32')
    if 'seed' not in spec:raise ValueError('selection requires explicit generation seed')
    if 'instances' in spec:
        if not isinstance(spec['instances'],list) or not spec['instances']:raise ValueError('selection instances must be nonempty')
    else:
        if type(spec.get('count'))is not int or spec['count']<1:raise ValueError('selection count must be positive')
        sizes=spec.get('city_counts')
        if not isinstance(sizes,list) or not sizes or any(type(n)is not int or n<3 for n in sizes):raise ValueError('selection city_counts must be integers >=3')
        from .recipes import normalize_rules
        normalize_rules(dict(rules=spec.get('rules')))


def relative_score(values,baseline):
    if len(values)!=len(baseline) or not values:raise ValueError('paired nonempty panel values required')
    if any(not math.isfinite(v) or v<=0 for v in values+baseline):raise ValueError('positive finite tour lengths required')
    return statistics.fmean(100*(v/b-1) for v,b in zip(values,baseline))


def generate_panel(spec):
    from .recipes import normalize_rules,dispatch
    from .instance_design import generate_coordinates
    if spec.get('protocol')!='synthetic_stable_selection_v1':raise ValueError('synthetic selection protocol required')
    if 'instances' in spec:
        yield from spec['instances']
        return
    count=spec['count'];sizes=spec['city_counts']
    if type(count) is not int or count<1 or not sizes or any(type(n)is not int or n<3 for n in sizes):
        raise ValueError('panel count and city_counts must be positive')
    rules=normalize_rules(dict(rules=spec['rules']))
    seeds=[int(digest('selection:'+str(spec['seed'])+':'+str(i))[:8],16) for i in range(count)]
    plan=dispatch(rules,seeds);versions={r['version']:r for r in rules}
    for i,item in enumerate(plan):
        n=sizes[i%len(sizes)];rule=versions[item['rule_version']]
        xy=generate_coordinates(rule['source'],rule['parameters'],n,item['instance_seed'],spec.get('generator_seconds',10))
        if xy!=generate_coordinates(rule['source'],rule['parameters'],n,item['instance_seed'],spec.get('generator_seconds',10)):
            raise ValueError('selection generator is not reproducible')
        points=np.asarray(xy);matrix=np.linalg.norm(points[:,None]-points[None,:],axis=2).tolist()
        yield dict(id=f'selection_{i:04d}',split='selection',instance=dict(distance_matrix=matrix),
            n_cities=n,generator_seed=item['instance_seed'],rule_version=item['rule_version'])


class ObjectiveAdapter:
    def __init__(self,adapter):self.adapter=adapter
    def solver_input(self,instance):return self.adapter.solver_input(instance)
    def objective(self,instance,solution):return self.adapter.objective(instance,solution)
    def score(self,instance,solution):return self.objective(instance,solution),None


class StableSelector:
    def __init__(self,engine):
        self.engine=engine;self.spec=engine.config['stable_selection']
        validate_spec(self.spec)
        self.archive=Archive(engine.archive.root/'selection')
        identity=dict(spec=self.spec,seconds=engine.runner.limit,memory_mb=engine.runner.memory_mb,
            workers=engine.workers,environment=engine.config.get('environment_manifest'),
            runner=digest(Path(__file__).with_name('runner.py').read_text(encoding='utf-8')))
        self.identity=digest(canonical(identity))
        if self.archive.of('identity'):
            if self.archive.of('identity')[0]!=identity:raise ValueError('selection conditions changed')
        else:self.archive.add('identity',identity)

    def panel(self):
        path=self.archive.root/'panel.json'
        if path.exists():
            value=json.loads(path.read_text(encoding='utf-8'))
            if not self.archive.of('panel') or self.archive.of('panel')[0]['sha256']!=digest(canonical(value)):
                raise ValueError('selection panel changed')
            return value
        rows=[]
        training={digest(canonical(self.engine.adapter.solver_input(self.engine.adapter.load(r)))) for r in self.engine.rows}
        seen=set()
        for index,row in enumerate(generate_panel(self.spec)):
            if row.get('split')!='selection' or row.get('origin')=='tsplib' or 'tsplib' in str(row.get('path','')).lower():
                raise ValueError('selection must use independent synthetic rows')
            value=self.engine.adapter.solver_input(self.engine.adapter.load(row))
            matrix=np.asarray(value['distance_matrix'],dtype=float)
            if (matrix.ndim!=2 or matrix.shape[0]<3 or matrix.shape[0]!=matrix.shape[1]
                    or not np.isfinite(matrix).all() or (matrix<0).any()
                    or not np.allclose(matrix,matrix.T) or not np.allclose(np.diag(matrix),0)):
                raise ValueError('selection requires finite symmetric nonnegative distance matrices')
            key=digest(canonical(value))
            if key in training or key in seen or row['id'] in seen:raise ValueError('selection instance overlaps training or panel')
            seen.update((key,row['id']))
            folder=self.archive.root/'instances';folder.mkdir(exist_ok=True)
            target=folder/f'{index:04d}.npz';np.savez(target,distance_matrix=matrix)
            from .config import file_hash
            saved={k:v for k,v in row.items() if k not in ('instance','path','sha256')}
            rows.append(dict(saved,path=str(target.resolve()),sha256=file_hash(target),instance_hash=key))
            if self.engine.config.get('console_progress') and ((index+1)%8==0):
                print(f'Prepare selection | {index+1}/{self.spec.get("count",len(rows))}',flush=True)
        if not rows:raise ValueError('selection panel is empty')
        self.archive.add('panel',dict(sha256=digest(canonical(rows))))
        _atomic(path,canonical(rows));return rows

    def validate_training(self,rows):
        private={r['instance_hash'] for r in self.panel()}
        if any(digest(canonical(self.engine.adapter.solver_input(self.engine.adapter.load(r)))) in private for r in rows):
            raise ValueError('training overlaps independent selection instances')

    def execute(self,source,rows):
        engine=self.engine;h=digest(source);records={r['key']:r for r in self.archive.of('execution')}
        solver_seed=self.spec.get('solver_seed',self.spec['seed'])
        finished=sum(r['source_hash']==h for r in records.values())
        if engine.config.get('console_progress') and finished<len(rows):
            print(f'Select {h[:8]} | {finished}/{len(rows)} | workers={engine.workers}',flush=True)
        def jobs():
            for row in rows:
                key=digest(canonical(dict(source=h,instance=row['instance_hash'],seed=solver_seed,identity=self.identity)))
                if key in records:continue
                from .config import file_hash
                if file_hash(row['path'])!=row['sha256']:raise ValueError('selection instance changed')
                instance=engine.adapter.load(row)
                if any(r['key']==key for r in self.archive.of('execution_start')):
                    raise RuntimeError('selection execution outcome unknown; not silently replayed: '+row['id'])
                yield row,instance,key
        def work(job):
            row,instance,key=job
            def launched():
                self.archive.add('execution_start',dict(key=key,id=row['id'],source_hash=h))
                engine.ledger.charge('case_runs',1,purpose='stable_selection',execution_key=key)
            record=engine.runner.case(source,ObjectiveAdapter(engine.adapter),instance,solver_seed,on_started=launched)
            return dict(key=key,id=row['id'],source_hash=h,**record)
        for job,record in completed_tasks(jobs(),work,engine.workers):
            self.archive.add('execution',record);records[record['key']]=record
            if engine.config.get('console_progress') and len([r for r in records.values() if r['source_hash']==h])%8==0:
                print(f'Select {h[:8]} | {len([r for r in records.values() if r["source_hash"]==h])}/{len(rows)} | workers={engine.workers}',flush=True)
        return [records[digest(canonical(dict(source=h,instance=r['instance_hash'],seed=solver_seed,identity=self.identity)))] for r in rows]

    def observe(self,candidate_id):
        engine=self.engine;c=engine.candidates()[candidate_id]
        self.validate_training(engine.rows)
        previous=[r for r in self.archive.of('score') if r['source_hash']==c['source_hash']]
        if previous:return previous[0]
        rows=self.panel();baseline=self.execute(self.spec['baseline_source'],rows)
        if not all(r['valid'] for r in baseline):raise RuntimeError('fixed selection baseline invalid; records retained')
        actual=self.execute(engine.archive.read_source(c['source_hash']),rows)
        valid=all(r['valid'] for r in actual)
        value=dict(source_hash=c['source_hash'],candidate_id=candidate_id,valid=valid,
            score=relative_score([r['objective'] for r in actual],[r['objective'] for r in baseline]) if valid else None,
            metric=METRIC,panel_identity=self.identity)
        self.archive.add('score',value)
        engine.archive.add('stable_selection_score',value)
        return value

    def best(self,candidates):
        scores={r['source_hash']:r for r in self.archive.of('score') if r['valid']}
        eligible=[c for c in candidates.values() if c['eligibility'] and c['source_hash'] in scores]
        if not eligible:return None
        winner=min(eligible,key=lambda c:scores[c['source_hash']]['score'])
        return dict(winner,selection_score=scores[winner['source_hash']]['score'],selection_metric=METRIC)
