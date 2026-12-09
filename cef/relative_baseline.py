"""Explicit dynamic training protocol with immutable measured initial-solver denominators."""
import copy
import math
from pathlib import Path
from .patch import digest
from .store import canonical
from .config import file_hash
from .stable_selection import ObjectiveAdapter, relative_score

PROTOCOL='relative_baseline_dynamic_v1'
METRIC='mean_relative_length_to_fixed_baseline_pct'
TARGET_SIZES=(100,500,1000)

def active(config):
    return config.get('training_protocol',config.get('data_manifest',{}).get('training_protocol'))==PROTOCOL

def denominator(instance):
    value=instance.get('training_baseline',{}).get('objective')
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<=0:
        raise ValueError('positive frozen training baseline required')
    return value

def validate_coverage(rows,default=100):
    sizes={r.get('n_cities',default) for r in rows}
    if not set(TARGET_SIZES)<=sizes:
        raise ValueError('dynamic challenge coverage requires actual dispatched 100/500/1000 city cases')

def source_binding(config):
    binding=config.get('relative_baseline_source')
    if not isinstance(binding,dict) or not binding.get('path') or file_hash(binding['path'])!=binding.get('sha256'):
        raise ValueError('explicit unchanged relative baseline source receipt required')
    warm=config.get('warm_start_receipt')
    if warm and binding!=warm:raise ValueError('relative baseline must be the frozen initial solver')
    return binding

def prepare_row(engine,row,contract=None,seed=None,*,allow_execute=True):
    if not active(engine.config):return copy.deepcopy(row)
    binding=source_binding(engine.config)
    source=Path(binding['path']).read_text(encoding='utf-8-sig')
    instance=engine.adapter.load(row)
    instance.pop('training_baseline',None)
    matrix_hash=digest(canonical(engine.adapter.solver_input(instance)))
    seed=engine.config['evaluation_seed_manifest'][row['id']] if seed is None else seed
    shared=engine.shared_measurements
    if shared is None:raise ValueError('relative baseline requires shared measurements')
    effective=contract or shared.contract(engine)
    effective=copy.deepcopy(effective)
    if engine.config.get('measured_research_loop_v1'):effective.setdefault('active_parallel_cases',engine.workers)
    previous=row.get('training_baseline')
    if previous:
        denominator(dict(training_baseline=previous))
        if (previous['source_hash']!=digest(source) or previous['instance_hash']!=matrix_hash or
                previous['solver_seed']!=seed or previous['contract']!=effective):
            raise ValueError('frozen training baseline source/matrix/conditions changed')
        observations=[r for r in shared.archive.of('observation') if r.get('observation_id',r['key'])==previous['observation_id']]
        if len(observations)!=1:raise ValueError('frozen baseline observation missing or ambiguous')
        observed=observations[0]
        identity=observed['identity'];record=observed['record']
        if observed['record_hash']!=digest(canonical(record)):raise ValueError('frozen baseline observation content changed')
        from .measurements import execution_binding
        if (identity['source_hash']!=digest(source) or identity['seed']!=seed or identity['contract']!=effective or
                identity['instance_hash']!=digest(canonical(execution_binding(instance,effective))) or not record.get('valid') or
                record['objective']!=previous['objective'] or engine.adapter.objective(instance,record.get('solution'))!=previous['objective']):
            raise ValueError('frozen baseline observation binding or objective changed')
        return copy.deepcopy(row)
    if not allow_execute:
        from .measurements import observation_key
        key=observation_key(source,instance,seed,effective)
        if not any(r['key']==key for r in shared.archive.of('observation')):
            raise ValueError('fixed baseline observation missing; prepare adopted training rows before terminal selection')
    def launched():
        engine.ledger.charge('case_runs',1,purpose='relative_baseline')
    record,reused=shared.execute_case(engine,source,instance,seed,
        active_parallel_cases=effective.get('active_parallel_cases',engine.workers),adapter=ObjectiveAdapter(engine.adapter),on_started=launched)
    if not record.get('valid'):
        raise RuntimeError('fixed training baseline invalid; observation retained; no replacement: '+str(record.get('error')))
    objective=engine.adapter.objective(instance,record.get('solution'))
    if not math.isclose(objective,record['objective'],rel_tol=0,abs_tol=1e-9):
        raise ValueError('baseline recorded objective differs from independently recomputed tour')
    result=copy.deepcopy(row)
    value=dict(objective=objective,source_hash=digest(source),source=binding,instance_hash=matrix_hash,
               solver_seed=seed,contract=effective,observation_id=record['observation_id'],protocol=PROTOCOL)
    denominator(dict(training_baseline=value))
    result['training_baseline']=value
    return result
