"""Paired research-program evolution. Final test data never enters this runner."""
import copy
import json
import math
import time
from pathlib import Path

from .engine import Engine
from .model import Model
from .patch import digest
from .research_policy import ProgramStore
from .runner import Runner
from .store import Archive, canonical
from .task_tools import _atomic
from .tasks import TaskAdapter


def validate_development(manifest, training):
    if manifest.get('protocol') != 'rsi_synthetic_development_v1':
        raise ValueError('RSI requires a separate synthetic development manifest, not TSPLIB')
    rows = manifest.get('instances')
    if not isinstance(rows, list) or not rows:
        raise ValueError('development instances must be nonempty')
    adapter = TaskAdapter('tsp')
    train_hashes = {digest(canonical(adapter.solver_input(adapter.load(row)))) for row in training}
    seen = set()
    for row in rows:
        if row.get('split') != 'validation' or row.get('origin') == 'tsplib':
            raise ValueError('development rows must be independent synthetic validation instances')
        if 'tsplib' in str(row.get('path', '')).lower():
            raise ValueError('TSPLIB cannot select research programs')
        instance = adapter.load(row)
        reference = instance.get('reference')
        if not isinstance(reference, (int, float)) or not math.isfinite(reference) or reference <= 0:
            raise ValueError('development requires positive matched reference values')
        key = digest(canonical(adapter.solver_input(instance)))
        if key in train_hashes or key in seen:
            raise ValueError('development instance duplicates training or another development instance')
        if row['id'] in seen:
            raise ValueError('duplicate development id')
        seen.update((key, row['id']))
    return rows


def select_program(baseline, challenger):
    """No invented weighted utility: quality and measured resources must dominate."""
    if len(baseline) != len(challenger) or not baseline:
        raise ValueError('paired research episodes required')
    better = False
    for a, b in zip(baseline, challenger):
        if a['task_id'] != b['task_id']:
            raise ValueError('research comparison conditions differ')
        if not a['valid'] or not b['valid'] or a['unknown_requests'] or b['unknown_requests']:
            return dict(accepted=False, reason='invalid solver or unknown model usage')
        if a['completed_iterations'] != b['completed_iterations']:
            raise ValueError('research comparison candidate counts differ')
        for key in ('mean_gap_pct', 'known_tokens', 'case_runs', 'analysis_seconds'):
            av, bv = a[key], b[key]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (av, bv)):
                raise ValueError('finite measured results required')
            if bv > av:
                return dict(accepted=False, reason='quality/resource tradeoff; no Pareto dominance')
            better |= bv < av
    return dict(accepted=better, reason='measured Pareto improvement' if better else 'no measured improvement')


def _clean_config(config):
    # Select only research configuration; never forward benchmark bindings to an agent.
    c = copy.deepcopy(config)
    for key in ('alternating_agents', 'manual_rounds', 'alternating_data_config',
                'round_benchmark', 'evaluate_each_round', 'baseline_benchmark',
                'warm_start_source', 'warm_start_receipt', 'research_policy_registry',
                'research_policy_source', 'implementation_source_manifest',
                'reference_backend_manifest', 'alternating_initial_evaluation', 'terminal_selection'):
        c.pop(key, None)
    c['data_manifest'] = {k: v for k, v in c['data_manifest'].items()
                          if k in ('train', 'training_protocol')}
    return c


def make_task(config, parent_source, development, iterations=1, solver_seed=2025):
    if (config.get('task') != 'tsp' or not config.get('agent_task_runtime_v2')
            or not config.get('agent_tool_loop_v1')):
        raise ValueError('RSI v1 uses the current native-tool TSP algorithm-design runtime')
    if type(iterations) is not int or iterations < 1:
        raise ValueError('iterations must be a positive candidate count')
    if type(solver_seed) is not int or not 0 <= solver_seed < 2**32:
        raise ValueError('invalid solver seed')
    c = _clean_config(config)
    if c.get('stable_selection'):
        from .stable_selection import validate_spec
        validate_spec(c['stable_selection'])
    train = c['data_manifest']['train']
    if not train or any(r.get('split') != 'train' for r in train):
        raise ValueError('research task requires training rows only')
    rows = validate_development(development, train)
    if (c.get('stable_selection') or {}).get('instances'):
        validate_development(development,c['stable_selection']['instances'])
    adapter = TaskAdapter('tsp')
    # Capture matrices, not mutable paths, in the task identity and the episode.
    c['data_manifest']['train'] = [dict({k:v for k,v in row.items() if k != 'path'},
        instance=adapter.load(row)) for row in train]
    validation = [dict(id=r['id'], split='validation', instance=adapter.load(r)) for r in rows]
    c.update(stop_rule='iterations', max_iterations=iterations, evaluation_policy='joint_only',
        evaluation_seed_manifest={r['id']: solver_seed for r in train})
    if c.get('common_start_probe'):
        from .config import freeze_research_contract
        for key in ('state_selection_seed','probe_restart_seeds','research_contract_version',
                    'research_prompt_version','trace_policy','probe_seed_derivation'):
            c.pop(key,None)
        c=freeze_research_contract(c)
    for key in ('max_case_runs','max_wallclock_s','max_llm_requests','max_llm_tokens','max_analysis_seconds'):
        c[key] = None
    return dict(config=c, parent_source=parent_source, development=validation, solver_seed=solver_seed)


def make_data_task(config,parent_source,comparison_source,development,iterations=1,solver_seed=2025):
    """Data policy varies; the algorithm research program and selector stay fixed."""
    if not config.get('alternating_data_config') or not config.get('integrated_feedback_v1'):
        raise ValueError('data RSI requires the integrated alternating data configuration')
    if digest(parent_source)==digest(comparison_source):raise ValueError('data RSI requires a distinct fixed comparison solver')
    task=make_task(config,parent_source,development,iterations,solver_seed)
    c=task['config']
    c.update(alternating_agents=True,alternating_data_config=copy.deepcopy(config['alternating_data_config']),
        data_discrimination_v1=True,measured_research_loop_v1=True)
    # Formal data provenance remains executable; make_task's matrix snapshot is
    # retained in task identity to detect changed training files.
    task['training_snapshot']=copy.deepcopy(c['data_manifest'])
    c['data_manifest']=copy.deepcopy(config['data_manifest'])
    c['data_manifest'].pop('test',None)
    if config.get('research_policy_source'):c['research_policy_source']=copy.deepcopy(config['research_policy_source'])
    elif config.get('research_policy_registry'):
        store=ProgramStore(config['research_policy_registry'])
        c['research_policy_source']=dict(source_hash=store.current(),source=store.archive.read_source(store.current()))
    else:
        from .research_policy import DEFAULT_SOURCE
        c['research_policy_source']=dict(source_hash=digest(DEFAULT_SOURCE),source=DEFAULT_SOURCE)
    task.update(scope='data',comparison_source=comparison_source)
    return task


def task_identity(task):
    c = {k:v for k,v in task['config'].items() if k != 'run_dir'}
    return digest(canonical(dict(config=c, parent_source=task['parent_source'],
        development=task['development'], solver_seed=task['solver_seed'],
        data_scope={k:task[k] for k in ('scope','comparison_source','training_snapshot') if k in task})))


def run_episode(task, program, folder, model_factory=Model):
    """Actual CEF generation followed by independent Runner scoring of its chosen solver."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(task_id=task_identity(task), program_hash=program.source_hash,
        implementation={p.name:digest(p.read_text(encoding='utf-8'))
                        for p in Path(__file__).parent.glob('*.py')})
    pin = folder/'identity.json'
    if pin.exists():
        if json.loads(pin.read_text(encoding='utf-8')) != identity:
            raise ValueError('research episode identity changed')
    else:
        _atomic(pin, canonical(identity))
    result_path = folder/'result.json'
    if result_path.exists():
        saved=json.loads(result_path.read_text(encoding='utf-8'))
        if saved['valid'] and digest((folder/'best_solver.py').read_text(encoding='utf-8'))!=saved['source_hash']:
            raise ValueError('graded solver source changed')
        return saved
    started = time.monotonic()
    c = copy.deepcopy(task['config'])
    data_scope=task.get('scope')=='data'
    policy_key='data_policy_source' if data_scope else 'research_policy_source'
    c.update(run_dir=str(folder/'search'))
    c[policy_key]=dict(source_hash=program.source_hash, source=program.source)
    if data_scope:
        from .alternating import AlternatingEngine
        from .integrated_data import IntegratedDataProvider
        warm=folder/'parent.py';_atomic(warm,task['parent_source']);c['warm_start_source']=str(warm)
        engine=AlternatingEngine(c,None)
    else:engine = Engine(c, None)
    engine._private_eval_hashes={digest(canonical(engine.adapter.solver_input(r['instance']))) for r in task['development']}
    engine.validate_private_overlap(engine.rows)
    engine.model = model_factory(c, engine.archive, engine.ledger)
    if data_scope:engine.data_provider=IntegratedDataProvider(c['alternating_data_config'],engine.model)
    if not engine.candidates():
        engine.register('warm_start' if data_scope else 'seed', task['parent_source'], initialization='paired RSI fixed parent')
        if data_scope:engine.register('rsi_anchor',task['comparison_source'],initialization='fixed data-policy witness')
    initialization=[('rsi_initial','warm_start' if data_scope else 'seed')]
    if data_scope:initialization.append(('rsi_anchor','rsi_anchor'))
    for stage,cid in initialization:
        if any(m['measurement_id']==stage+':P' for m in engine.archive.of('measurement')):continue
        if engine.archive.of('training_epoch'):raise RuntimeError('RSI initialization missing after research started')
        if stage not in engine.ledger.reservations():engine.ledger.reserve(stage,len(engine.rows))
        try:
            engine.evaluate({'P':cid},stage,stage)
        finally:
            engine.ledger.release(stage)
    if data_scope and not engine.archive.of('training_epoch') and not engine.candidates()['rsi_anchor']['eligibility']:
        raise RuntimeError('fixed data-policy comparison solver is invalid on the initial training task')
    output = engine.run()
    program_failed=output['status']=='failed' and str(output.get('reason','')).startswith('ResearchProgramError:')
    if output['status'] != 'finished' and not program_failed:
        raise RuntimeError('research episode incomplete: '+str(output.get('reason')))
    offspring=[c for cid,c in engine.candidates().items() if c.get('variant')=='PAB' and c['eligibility']]
    # This task asks for a generated complete solver. A failed generation is not
    # replaced with the initial parent, even though that parent was measured.
    best = (engine.best() if engine.selector is not None else min(offspring,key=lambda item:item['fitness'])) if offspring else None
    source = engine.archive.read_source(best['source_hash']) if best else None
    if source:_atomic(folder/'best_solver.py', source)
    # Development results live outside the search archive and research materials.
    evaluation = Archive(folder/'development')
    validate_development(dict(protocol='rsi_synthetic_development_v1',instances=task['development']),engine.rows)
    if engine.selector is not None:
        validate_development(dict(protocol='rsi_synthetic_development_v1',instances=task['development']),engine.selector.panel())
    runner = Runner(c['solver_time_limit_s'], c.get('memory_mb',1024))
    for row in (task['development'] if source and not program_failed else []):
        if any(r['id'] == row['id'] for r in evaluation.of('case')):
            continue
        if any(r['id']==row['id'] for r in evaluation.of('case_started')):
            raise RuntimeError('development execution outcome unknown; retained start is not automatically replayed: '+row['id'])
        def launched():
            evaluation.add('case_started',dict(id=row['id'],source_hash=best['source_hash'],seed=task['solver_seed']))
        record = runner.case(source, engine.adapter, row['instance'], task['solver_seed'],on_started=launched)
        evaluation.add('case', dict(id=row['id'], **record))
    records = evaluation.of('case')
    charges = [r for r in engine.archive.of('charge') if r['resource'] == 'llm_tokens']
    requests = engine.archive.of('provider_request')
    unknown = sum(not r.get('usage_known',True) for r in charges)
    unknown += max(0, len(requests)-len(charges))
    experimental_starts={(r['experiment_id'],r['id']) for r in engine.archive.of('experimental_case_start')}
    experimental_ends={(r['experiment_id'],r['id']) for r in engine.archive.of('experimental_execution')}
    unknown_experiments=len(experimental_starts-experimental_ends)
    generation_starts={(r['experiment_id'],r['seed']) for r in engine.archive.of('experimental_generation_start')}
    generation_ends={(r['experiment_id'],r['seed']) for r in engine.archive.of('experimental_generation')}
    unknown_generations=len(generation_starts-generation_ends)
    # An unmetered fake or custom provider cannot masquerade as zero-token research.
    if engine.archive.of('agent_task_complete') and not charges:
        unknown = max(unknown,1)
    valid = bool(best) and not program_failed and not unknown_experiments and not unknown_generations and len(records) == len(task['development']) and all(r['valid'] for r in records)
    result = dict(task_id=identity['task_id'], program_hash=program.source_hash,
        source_hash=best['source_hash'] if best else None, valid=valid,
        mean_gap_pct=sum(r['fitness'] for r in records)/len(records) if valid else None,
        known_tokens=sum(r['amount'] for r in charges if r.get('usage_known',True)),
        unknown_requests=unknown, case_runs=engine.ledger.used('case_runs')+
            len(experimental_starts)+sum(r['started'] for r in records),
        unknown_experimental_outcomes=unknown_experiments,
        unknown_generator_outcomes=unknown_generations,
        analysis_seconds=engine.ledger.used('analysis_seconds'),
        selected_parent=bool(best and best['candidate_id'] in ('seed','warm_start','rsi_anchor')),valid_generated_solvers=len(offspring),
        completed_iterations=engine.completed_iterations(), wallclock_s=time.monotonic()-started,
        training_fitness=best['fitness'] if best else None, unit='percent', development_cases=records,
        error=output.get('reason') if program_failed else 'no valid generated solver' if not best else None)
    _atomic(result_path, canonical(result))
    return result


def evolve(store, tasks, root, updates, model_factory=Model):
    """One proposed program per update; all proposal and comparison work is retained."""
    from .tool_agents import run_research_improver
    if any(t.get('scope','algorithm')!=store.kind for t in tasks):raise ValueError('RSI task scope differs from program registry')
    if type(updates) is not int or updates < 1:
        raise ValueError('updates must be positive')
    root = Path(root)
    journal = Archive(root)
    owner = root/'tasks.json'
    plan = dict(task_ids=[task_identity(t) for t in tasks], updates=updates,
        registry=str(store.archive.root.resolve()))
    if not tasks:
        raise ValueError('at least one paired research task required')
    if owner.exists():
        if json.loads(owner.read_text(encoding='utf-8')) != plan:
            raise ValueError('RSI resume tasks or update count changed')
    else:
        _atomic(owner, canonical(plan))
    while len(journal.of('update_complete')) < updates:
        index = len(journal.of('update_complete'))+1
        folder = root/f'update_{index:03d}'
        folder.mkdir(exist_ok=True)
        pending = [r for r in journal.of('update_started') if r['index'] == index]
        parent = pending[0]['parent_hash'] if pending else store.current()
        if not pending:
            journal.add('update_started', dict(index=index,parent_hash=parent))
        episode_folders=[root/'episodes'/digest(task_identity(t)+parent)[:16] for t in tasks]
        baseline = [run_episode(t,store.load(parent),p,model_factory)
                    for t,p in zip(tasks,episode_folders)]
        c = copy.deepcopy(tasks[0]['config'])
        c.pop('alternating_agents',None)
        key='data_policy_source' if store.kind=='data' else 'research_policy_source'
        c.update(run_dir=str(folder/'improver'))
        c[key]=dict(source=store.archive.read_source(parent),source_hash=parent)
        improver = Engine(c,None)
        improver.model = model_factory(c,improver.archive,improver.ledger)
        # Supply actual training traces, never development coordinates or per-case scores.
        traces=[]
        for p in episode_folders:
            a=Archive(p/'search')
            for complete in a.of('agent_task_complete'):
                session=Archive(Path(complete['task'])/'session')
                traces.append(dict(task=complete,records=session.records))
        feedback=dict(training_trajectories=traces,
            baseline=[{k:v for k,v in r.items() if k != 'development_cases'} for r in baseline],
            previous_comparisons=public_feedback(journal.of('update_complete')))
        proposal_path=folder/'proposal.json'
        if proposal_path.exists():
            proposal=json.loads(proposal_path.read_text(encoding='utf-8'))
        else:
            proposal=run_research_improver(improver,improver.model,store,folder/'improver_task',feedback,parent_hash=parent)
            _atomic(proposal_path,canonical(proposal))
        candidate=store.propose(proposal['source'],parent,proposal['reason'])
        challenger=[run_episode(t,store.load(candidate),root/'episodes'/digest(task_identity(t)+candidate)[:16],model_factory)
                    for i,t in enumerate(tasks)]
        decision=select_program(baseline,challenger)
        comparison_id=digest(canonical(dict(parent=parent,candidate=candidate,
            baseline=baseline,challenger=challenger)))
        decision.update(comparison_id=comparison_id,parent_hash=parent,candidate_hash=candidate,
            baseline=baseline,challenger=challenger,
            proposal_usage=improver.archive.of('charge'))
        if not any(r['comparison_id']==comparison_id for r in store.archive.of('comparison')):
            store.archive.add('comparison',decision)
        if decision['accepted']:
            # Do not overwrite an unrelated concurrently selected program.
            if store.current() not in (parent,candidate):
                raise RuntimeError('research program incumbent changed during comparison')
            if store.current()!=candidate:store.activate(candidate,decision)
        journal.add('update_complete',dict(index=index,**decision))
        print(f'RSI update {index}/{updates} | accepted={decision["accepted"]} | {decision["reason"]}',flush=True)
    return dict(updates=journal.of('update_complete'),selected_program=store.current(),
        accounting='All proposal/comparison provider journals retained; tokens are not currency debits.')


def public_feedback(value):
    """Selection feedback can expose aggregate quality, never per-case holdout data."""
    if isinstance(value,list):return [public_feedback(v) for v in value]
    if isinstance(value,dict):return {k:public_feedback(v) for k,v in value.items() if k!='development_cases'}
    return value
