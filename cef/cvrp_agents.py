"""CVRP data adapter for the existing alternating engine and native tool session."""
import copy
import hashlib
import json
import statistics
import uuid
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .config import load_json
from .cvrp_data import PROTOCOL, generate_instance, reference_for, save_row
from .data import receipt
from .recipes import normalize_rules, dispatch, city_count
from .store import canonical
from .task_tools import _atomic
from .tool_session import TaskPaused

DATA_SYSTEM = '''Design one supplemental CVRP generator proposal for the current complete solver.
Use task.json, training_cases.json and training_records.json to inspect measured weaknesses.
Use read_artifact, write_file, run_python, run_solver_experiment and measure_data_candidate
as needed to test a concrete implementation. Submit a rules proposal; each rule has name,
source or source_artifact, parameters, positive weight, and optional n_cities (including depot).
generate(n_cities,seed,parameters) returns exactly {coordinates,demands,capacity}:
distinct finite coordinates in [0,1], integer demands with depot 0 demand zero,
positive integer capacity and customer demands in 1..capacity. The host constructs the
original continuous Euclidean matrix. Use the supplied generator seed for all randomness.
The default size is not a restriction: rule n_cities may choose other sizes >=3.
measure_data_candidate executes selected indices of the same fixed 64-case plan used after
submission, with the actual reference and current complete solver. Reported percent gap is
100*(solver_cost/reference_cost-1). PyVRP references are independently checked feasible
upper bounds, not certified optima; negative gaps are valid. Partial measurements describe
only measured cases. The host evaluates all 64 before selecting old or new data. Existing
data may be retained with action=keep_current, reason, evidence_ids when a retained set exists.
Tool errors return actionable observations for repair. Deliver a coherent proposal; remaining
research questions can continue in later rounds. External tests are not available here.
'''


def report(rows, records, source_hash, seconds, seed):
    by_id={r['instance_id']:r for r in records}
    cases=[]
    for row in rows:
        r=by_id[row['id']]
        cases.append(dict(id=row['id'],valid=r['valid'],objective=r['objective'],reference=row['reference'],
            reference_gap_pct=r['fitness'],execution_error=r.get('error'),solver_seconds=r['elapsed'],
            observation_id=r.get('observation_id'),n_cities=row.get('n_cities'),
            rule_name=row.get('rule_name'),rule_version=row.get('rule_version')))
    valid=bool(cases) and all(r['valid'] for r in cases)
    return dict(valid=valid,unit='percent',metric='cvrp_feasible_reference_gap_pct',
        reference_accuracy=dict(kind='independently validated feasible route costs; optimality unknown',max_bound_gap_pct=None),
        calibration_source_hash=source_hash,solver_seed=seed,
        solver_time_limit_s=seconds,comparison='complete CVRP solver cost against frozen feasible references; not optimality gap',
        direction='larger mean reference gap is harder for this solver',
        mean_reference_gap_pct=statistics.fmean(r['reference_gap_pct'] for r in cases) if valid else None,
        per_instance=cases,rule_results=[])


def plan_for(proposal,seeds):
    rules=normalize_rules(proposal)
    return rules,dispatch(rules,seeds)


def prepare_cases(engine, context, proposal, indices):
    settings=context['settings'];seeds=context['payload']['instance_seeds']
    rules,plan=plan_for(proposal,seeds)
    if not isinstance(indices,list) or not indices or len(set(indices))!=len(indices) or any(type(i) is not int or not 0<=i<len(plan) for i in indices):
        raise ValueError('case_indices must be unique indices in this round fixed 64-case plan')
    key=hashlib.sha256(canonical(dict(rules=rules,seeds=seeds,settings=settings)).encode()).hexdigest()
    root=Path(context['root'])/'prepared'/key
    versions={r['version']:r for r in rules};rows={}
    for rule in rules:engine.archive.source(rule['source'])
    _atomic(root/'proposal.json',canonical(dict(rules=rules,seeds=seeds,settings=settings)))
    def prepare(index):
        if (engine.archive.root/'pause.request').exists():raise TaskPaused('pause requested during CVRP data preparation')
        item=plan[index];rule=versions[item['rule_version']];path=root/(item['id']+'.json')
        started=time.monotonic();reused=path.exists()
        if reused:
            row=load_json(path)
            from .config import file_hash
            if file_hash(row['path'])!=row['sha256']:raise ValueError('prepared CVRP matrix changed')
        else:
            n=city_count(item,settings['n_cities'])
            args=(rule['source'],rule['parameters'],n,item['instance_seed'],settings['generator_seconds'])
            instance=generate_instance(*args)
            if instance!=generate_instance(*args):raise ValueError('CVRP generator is not reproducible')
            engine.validate_private_overlap([dict(instance=instance)])
            ref=reference_for(instance,engine.archive.root.parent/'reference_cache',
                iterations=settings['reference_iterations'],seconds=settings['reference_seconds'],seed=settings['solver_seed'])
            row=save_row(root,item['id'],instance,group='supplement',reference=ref['objective'],
                reference_kind=ref['reference_kind'],generator_seed=item['instance_seed'],n_cities=n,
                rule_name=item['rule_name'],rule_version=item['rule_version'],task='cvrp',
                source_hash=hashlib.sha256(rule['source'].encode()).hexdigest(),reference_solution=ref['solution'],
                generator_parameters=rule['parameters'],generator_weight=rule['weight'],
                source=receipt(engine.archive.root/'sources'/(hashlib.sha256(rule['source'].encode()).hexdigest()+'.py')))
            _atomic(path,canonical(row))
        return index,row,reused,time.monotonic()-started
    with ThreadPoolExecutor(max_workers=min(engine.workers,len(indices))) as pool:
        futures=[pool.submit(prepare,index) for index in indices]
        for future in as_completed(futures):
            index,row,reused,elapsed=future.result();rows[index]=row
            engine.archive.add('cvrp_data_preparation',dict(id=row['id'],round=engine.training_epoch,
                reused=reused,wallclock_s=elapsed,reference_kind=row['reference_kind']))
            if engine.config.get('console_progress') and (len(rows)%8==0 or len(rows)==len(indices)):
                print(f'Prepare CVRP data | {len(rows)}/{len(indices)}',flush=True)
    return [rows[i] for i in indices],root


def measure_candidate(experiments,candidate_path,case_indices,solver_seeds=None,*,rules=None):
    if experiments.data_context is None:raise ValueError('CVRP candidate measurement requires a data-design task')
    context=experiments.data_context;tools=experiments.tools;engine=experiments.engine
    if (candidate_path is None)==(rules is None):raise ValueError('supply candidate_path OR rules')
    if solver_seeds is not None and solver_seeds != [context['settings']['solver_seed']]:
        raise ValueError('candidate-data measurement uses the fixed formal solver seed; solver experiments support seed overrides')
    if rules is None:
        kind,value=tools._material(candidate_path)
        proposal=json.loads(value) if kind=='text' else value
    else:proposal=dict(rules=rules,reason='candidate measurement')
    proposal=tools.resolve_data_proposal(proposal)
    rows,_=prepare_cases(engine,context,proposal,case_indices)
    records=engine.measure_rows(context['parent_id'],rows,
        'data_probe_'+hashlib.sha256(canonical(dict(proposal=proposal,indices=case_indices,round=engine.training_epoch)).encode()).hexdigest()[:18])
    measured=report(rows,records,engine.candidates()[context['parent_id']]['source_hash'],engine.runner.limit,context['settings']['solver_seed'])
    path=tools.results/(uuid.uuid4().hex+'.data.json');_atomic(path,canonical(measured))
    preview={k:v for k,v in measured.items() if k not in ('per_instance','rule_results')}
    return dict(ok=measured['valid'],**preview,cases=measured['per_instance'],
        artifact_id='execution:'+path.name,formal_case_count=64,measured_case_count=len(rows),
        scope='actual subset of fixed final generator plan; not full-set difficulty')


class CVRPDataProvider:
    def __init__(self,settings,model):self.settings=dict(settings);self.model=model

    def __call__(self,engine,round_number,parent):
        root=engine.archive.root/'data_design'/f'{round_number:03d}'
        result_path=root/'selected_manifest.json'
        if result_path.exists():
            result=load_json(result_path)
            if result['parent_hash']!=parent['source_hash']:raise ValueError('CVRP data stage parent changed')
            return result['data_manifest']
        original=[r for r in engine.frozen_config['data_manifest']['train'] if r.get('training_group')=='original']
        old=[r for r in engine.rows if r.get('training_group')=='supplement']
        current=engine.measure_rows(parent['candidate_id'],engine.rows,f'data_round_{round_number}:old')
        if not all(r['valid'] for r in current):raise ValueError('current solver invalid during data calibration; actual failures retained')
        seed=self.settings['solver_seed']
        seeds=[int.from_bytes(hashlib.sha256(f'cvrp:{self.settings["data_seed"]}:{round_number}:{i}'.encode()).digest()[:4],'big') for i in range(64)]
        current_rules={r['rule_version']:dict(name=r['rule_name'],source=engine.archive.read_source(r['source_hash']),
            parameters=r['generator_parameters'],weight=r['generator_weight'],version=r['rule_version'],
            n_cities=r['n_cities']) for r in old}
        payload=dict(task='Design supplemental CVRP training instances',instances=64,n_cities=self.settings['n_cities'],
            instance_seeds=seeds,global_round=round_number,calibration_source_hash=parent['source_hash'],
            current_rules=list(current_rules.values()),
            calibration_solver=engine.archive.read_source(parent['source_hash']),solver_seconds=engine.runner.limit,solver_seed=seed,
            current_data_available=bool(old),previous_results=report(old,current,parent['source_hash'],engine.runner.limit,seed) if old else {},
            objective='Find valid synthetic instances exposing measured weaknesses of the current complete CVRP solver')
        context=dict(root=str(root),settings=self.settings,payload=payload,parent_id=parent['candidate_id'])
        from .tool_agents import _run,_training_materials,binding
        artifacts=_training_materials(engine);artifacts['parent.py']=binding(payload['calibration_solver'])
        for i,rule in enumerate(payload['current_rules']):artifacts[f'generator_{i}.py']=binding(rule['source'])
        from .cvrp_data import UNIFORM_GENERATOR
        artifacts['generator_example.py']=binding(UNIFORM_GENERATOR)
        def submit(path,tools):
            value=load_json(path)
            if value.get('action')=='keep_current':
                if not old:raise ValueError('first round has no supplemental set; submit a generator proposal')
                if not isinstance(value.get('reason'),str) or not value['reason'].strip():raise ValueError('keep_current requires reason')
                return dict(accepted=True,value=value)
            value=tools.resolve_data_proposal(value)
            prepared,prepared_root=prepare_cases(engine,context,value,list(range(64)))
            from .cvrp_data import audit_rows
            audit_rows(original+prepared,PROTOCOL)
            measured=engine.measure_rows(parent['candidate_id'],prepared,f'data_round_{round_number}:new:{prepared_root.name}')
            if not all(r['valid'] for r in measured):
                failures=[dict(id=r['instance_id'],error=r.get('error')) for r in measured if not r['valid']]
                raise ValueError('current complete solver failed on proposed data; repair proposal or retain old data: '+canonical(failures))
            return dict(accepted=True,value=value)
        proposal=_run(engine,self.model,'data_designer',payload,root/'agent_task',artifacts,submit,
            {k:v for k,v in payload.items() if k!='calibration_solver'},self.settings,data_context=context)
        selected=old;decision='kept_current';new_report=None
        old_report=payload['previous_results']
        if proposal.get('action')!='keep_current':
            new,prepared_root=prepare_cases(engine,context,proposal,list(range(64)))
            records=engine.measure_rows(parent['candidate_id'],new,f'data_round_{round_number}:new:{prepared_root.name}')
            new_report=report(new,records,parent['source_hash'],engine.runner.limit,seed)
            if new_report['valid'] and (not old or new_report['mean_reference_gap_pct']>old_report['mean_reference_gap_pct']+1e-9):
                selected=new;decision='adopted_new'
        if not selected:raise ValueError('first supplemental proposal has no valid complete calibration')
        supplement=root/'supplement_manifest.json'
        _atomic(supplement,canonical(dict(protocol=PROTOCOL,diagnostic=False,train=selected)))
        data=dict(train=original+selected,training_protocol=PROTOCOL,supplement_manifest=receipt(supplement),
                  evaluation_metric='cvrp_equal_group_reference_gap_pct',test=engine.frozen_config['data_manifest'].get('test',[]))
        result=dict(parent_hash=parent['source_hash'],decision=decision,old_report=old_report,new_report=new_report,data_manifest=data)
        _atomic(result_path,canonical(result))
        engine.archive.add('data_round_complete',dict(round=round_number,parent_hash=parent['source_hash'],
            manifest=receipt(supplement),evaluation=receipt(result_path),decision=decision))
        return data
