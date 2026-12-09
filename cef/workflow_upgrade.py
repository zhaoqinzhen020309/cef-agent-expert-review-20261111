"""Explicit offline branch at a completed round; original evidence is immutable."""
import copy
import json
import shutil
from datetime import datetime
from pathlib import Path

from .config import file_hash, load_json, validate
from .data import receipt
from .store import canonical
from .task_tools import _atomic

PROJECT=Path(__file__).resolve().parents[1]
CHANGED={'cef/workflow_tools.py','cef/workflow_upgrade.py','cef/task_tools.py',
         'cef/task_experiments.py','cef/tool_agents.py','cef/tool_session.py',
         'cef/config.py','scripts/cef_alternating_launcher.py','runCEFAuto.py',
         'upgradeCEFResearch.py'}


def completed_boundary(history):
    rounds=[e['data']['round'] for e in history if e['kind']=='round_complete']
    if not rounds or rounds!=list(range(1,len(rounds)+1)):
        raise ValueError('a completed contiguous round history is required')
    if any(e['data']['target_round']>rounds[-1] for e in history if e['kind']=='manual_step_requested'):
        raise ValueError('pending round must complete before workflow upgrade')
    if any(e['kind']=='manual_finished' for e in history):
        raise ValueError('finished search must not be upgraded')
    return rounds[-1]


def upgrade_run(source,destination=None,*,check=False):
    source=Path(source).resolve()
    if (source/'search/owner.lock').exists():raise ValueError('source search has an owner; stop it at a completed round first')
    if (source/'workflow_upgrade_pending.json').exists():raise ValueError('incomplete upgrade cannot be used as a source')
    config=load_json(source/'search_config.json')
    raw=(source/'search/facts.jsonl').read_bytes()
    history=[json.loads(line) for line in raw.decode('utf-8').splitlines()]
    number=completed_boundary(history)
    if [e['data'] for e in history if e['kind']=='manifest']!=[config] or Path(config['run_dir']).resolve()!=source/'search':
        raise ValueError('original journal/config identity mismatch')
    if not (config.get('manual_rounds') and config.get('exploration_efficiency_v1')):
        raise ValueError('upgrade requires the existing manual efficient measured workflow')
    if config.get('research_workflow_tools_v1'):
        raise ValueError('workflow tools already enabled; resume/next the existing branch')
    updated=[];changes=[]
    for old in config.get('implementation_source_manifest',[]):
        path=Path(old['path']).resolve();name=path.relative_to(PROJECT).as_posix()
        frozen=source/'search/runtime_snapshot'/name
        if not frozen.is_file() or file_hash(frozen)!=old['sha256']:
            raise ValueError('original runtime snapshot changed: '+name)
        now=receipt(path)
        if now['sha256']!=old['sha256']:
            if name not in CHANGED:raise ValueError('unrelated runtime change: '+name)
            changes.append(dict(path=name,before=old['sha256'],after=now['sha256']))
        updated.append(now)
    for name in sorted(CHANGED):
        path=PROJECT/name
        if path.is_file() and not any(r['path']==str(path.resolve()) for r in updated):
            updated.append(receipt(path))
    destination=Path(destination).resolve() if destination else source.with_name('continued_workflow_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if destination==source or destination.exists() or destination.parent!=source.parent:
        raise ValueError('a new sibling destination is required')
    new=copy.deepcopy(config)
    new.update(run_dir=str(destination/'search'),research_workflow_tools_v1=True,
               implementation_source_manifest=updated)
    validate(new,formal=not config.get('diagnostic_run',False))
    proof=dict(source_run=str(source),completed_rounds=number,next_round=number+1,
        source_config=receipt(source/'search_config.json'),source_journal=receipt(source/'search/facts.jsonl'),
        changed_runtime=changes,policy='explicit completed-boundary fork; historical events retain their original artifact references',
        model_requests=0)
    if check:return proof
    if any(p.is_symlink() for p in source.rglob('*')):raise ValueError('upgrade cannot copy symbolic links')
    shutil.copytree(source,destination,ignore=shutil.ignore_patterns('owner.lock','__pycache__'))
    pending=destination/'workflow_upgrade_pending.json'
    _atomic(pending,canonical(proof))
    (destination/'search/runtime_snapshot').rename(destination/'search/runtime_snapshot_before_workflow')
    history=copy.deepcopy(history)
    for event in history:
        if event['kind']=='manifest':event['data']=new
    _atomic(destination/'search_config.json',canonical(new))
    _atomic(destination/'search/facts.jsonl',''.join(canonical(e)+'\n' for e in history))
    from .cli import freeze_runtime
    freeze_runtime(new['run_dir'],new)
    if (source/'search/facts.jsonl').read_bytes()!=raw:
        raise RuntimeError('source experiment advanced during upgrade; branch not ready')
    _atomic(destination/'workflow_upgrade.json',canonical(proof))
    pending.unlink()
    return destination
