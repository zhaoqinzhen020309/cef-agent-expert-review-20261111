"""Offline repair of the known built-in finish hook after accepted submission."""
import copy
from datetime import datetime
from pathlib import Path
import shutil

from .config import file_hash,load_json,validate
from .data import receipt
from .patch import digest
from .store import Archive,canonical
from .submission_recovery import records
from .task_tools import _atomic


def recover_run(source,destination=None,*,check=False):
    source=Path(source).resolve();project=Path(__file__).resolve().parents[1]
    if (source/'search/owner.lock').exists():raise ValueError('stop the experiment before recovery')
    if (source/'test').exists():raise ValueError('cannot repair an already tested output')
    config=load_json(source/'search_config.json');history=records(source/'search/facts.jsonl')
    if [r['data'] for r in history if r['kind']=='manifest']!=[config] or Path(config['run_dir']).resolve()!=source/'search':
        raise ValueError('matching frozen run and journal required')
    reason=load_json(source/'search/result.json').get('reason','')
    if not reason.startswith('ResearchProgramError: finish_task:'):
        raise ValueError('recorded finish_task failure required')
    done={r['data']['call_id'] for r in history if r['kind']=='model_response'}
    pending=[r['data'] for r in history if r['kind']=='model_start' and r['data']['call_id'] not in done]
    if len(pending)!=1 or pending[0]['role'] not in ('planner','editor'):
        raise ValueError('one pending accepted algorithm task required')
    started=pending[0];relative=Path('search/agent_tasks')/started['call_id'].replace(':','_')
    task=source/relative;session_records=records(task/'session/facts.jsonl')
    submitted=[r['data'] for r in session_records if r['kind']=='submitted']
    if len(submitted)!=1:raise ValueError('exactly one accepted task submission required')
    issued={r['data']['call_id'] for r in session_records if r['kind']=='tool_started'}
    completed={r['data']['call_id'] for r in session_records if r['kind']=='tool_completed'}
    if issued-completed:raise ValueError('unknown tool effects cannot be replayed')
    binding=load_json(task/'research_program.json')
    if digest(binding['source'])!=binding['source_hash']:raise ValueError('bound research program changed')
    from .research_policy import builtin_contract_upgrade,ResearchProgram,program_history
    fixed=builtin_contract_upgrade(binding['source'])
    if fixed is None:raise ValueError('only the known built-in contract defect may be repaired automatically')
    updated=[];changes=[]
    for old in config['implementation_source_manifest']:
        path=Path(old['path']).resolve();name=path.relative_to(project).as_posix()
        frozen=source/'search/runtime_snapshot'/name
        if not frozen.is_file() or file_hash(frozen)!=old['sha256']:raise ValueError('original snapshot changed: '+name)
        now=receipt(path)
        if now['sha256']!=old['sha256']:
            if name!='cef/research_policy.py':raise ValueError('unrelated implementation changed: '+name)
            changes.append(dict(path=name,before=old['sha256'],after=now['sha256']))
        updated.append(now)
    helper=receipt(Path(__file__))
    if not any(r['path']==helper['path'] for r in updated):updated.append(helper)
    if check:return dict(status='recoverable',role=started['role'],accepted_submission=True,
                         old_program=binding['source_hash'],new_program=digest(fixed),model_calls=0)
    destination=Path(destination).resolve() if destination else source.with_name('continued_hook_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if destination.parent!=source.parent or destination.exists() or destination==source:raise ValueError('new sibling directory required')
    if any(p.is_symlink() for p in source.rglob('*')):raise ValueError('recovery cannot follow symlinks')
    c=copy.deepcopy(config);c.update(run_dir=str(destination/'search'),implementation_source_manifest=updated)
    validate(c,formal=not c.get('diagnostic_run',False))
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns('owner.lock','__pycache__'))
    (destination/'search/runtime_snapshot').rename(destination/'search/runtime_snapshot_before_hook_repair')
    for event in history:
        if event['kind']=='manifest':event['data']=c
    _atomic(destination/'search/facts.jsonl',''.join(canonical(r)+'\n' for r in history))
    _atomic(destination/'search_config.json',canonical(c))
    from .cli import freeze_runtime
    freeze_runtime(c['run_dir'],c)
    from .alternating import AlternatingEngine
    from .tool_agents import validate_algorithm_submission
    engine=AlternatingEngine(c,None)
    value=submitted[0]['value']
    validate_algorithm_submission(engine,started['role'],started['payload'],value)
    program=ResearchProgram(fixed)
    handoff=program.finish(started['role'],value,program_history(engine))
    engine.ledger.charge('analysis_seconds',program.elapsed_seconds,tool='research_program_finish',
                         task=str(destination/relative),program_hash=program.source_hash,recovery=True)
    repair=dict(epoch=engine.training_epoch,kind='algorithm',previous_source_hash=binding['source_hash'],
                source_hash=program.source_hash,source=fixed,reason='explicit built-in flat-submission contract repair')
    engine.archive.add('research_program_repair',repair)
    engine.archive.add('research_program_task_complete',dict(task=str(destination/relative),role=started['role'],
        source_hash=program.source_hash,previous_source_hash=binding['source_hash'],handoff=handoff))
    engine.archive.add('agent_task_complete',dict(task=str(destination/relative),role=started['role'],
        model_turns=sum(r['kind']=='model_completed' for r in session_records),tool_calls=len(completed),
        python_checks=sum(r['kind']=='tool_completed' and r['data']['call']['function']['name']=='run_python' for r in session_records)))
    # This is the exact already accepted model output, not a fabricated decision.
    engine.archive.add('model_raw_response',dict(call_id=started['call_id'],role=started['role'],response=value,
                                               recovery='accepted native task; finish hook repaired'))
    class OfflineModel:
        def call(self,*args,**kwargs):raise AssertionError('offline recovery cannot request a model')
        def native_turn(self,*args,**kwargs):raise AssertionError('offline recovery cannot request a model')
    engine.model=OfflineModel()
    if engine.request(started['role'],started['payload'],started['call_id'])!=value:
        raise ValueError('accepted submission changed during recovery')
    provenance=dict(source_run=str(source),source_config=receipt(source/'search_config.json'),
        source_journal=receipt(source/'search/facts.jsonl'),changed_implementation=changes,
        old_program=binding['source_hash'],new_program=program.source_hash,
        role=started['role'],call_id=started['call_id'],model_calls=0,solver_calls=0,
        policy='Accepted model output preserved; only known built-in finish contract repaired and versioned')
    engine.archive.add('research_hook_repaired',provenance)
    _atomic(destination/'hook_repair_provenance.json',canonical(provenance))
    _atomic(destination/'hook_repair_ready.json',canonical(dict(status='ready_to_resume',run=str(destination),
        accepted_submission=True,next_stage='editor' if started['role']=='planner' else 'formal_evaluation',
        model_calls=0,solver_calls=0)))
    return destination
