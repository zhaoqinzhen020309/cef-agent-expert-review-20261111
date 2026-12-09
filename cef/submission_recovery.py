"""Explicit offline repair of a failed Planner source handoff, never a tool retry."""
import copy
from datetime import datetime
import json
from pathlib import Path
import shutil

from .config import file_hash, load_json, validate
from .data import receipt
from .patch import digest, check_source
from .store import Archive, canonical
from .task_tools import _atomic


REPAIRABLE = {'cef/task_tools.py', 'cef/task_experiments.py', 'cef/tool_agents.py'}


def records(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def pending_handoff(task):
    """Read-only proof: one pending submit and its immutable source export."""
    task = Path(task)
    events = records(task/'session/facts.jsonl')
    completed = {r['data']['call_id'] for r in events if r['kind'] == 'tool_completed'}
    pending = [r['data'] for r in events if r['kind'] == 'tool_started' and r['data']['call_id'] not in completed]
    if len(pending) != 1 or any(r['kind'] == 'submitted' for r in events):
        raise ValueError('recovery requires exactly one pending submission')
    start = pending[0]
    if start['call']['function']['name'] != 'submit_candidate':
        raise ValueError('unknown execution is not a source submission; effects cannot be repeated')
    args = json.loads(start['call']['function']['arguments'])
    if set(args) != {'content'} or not isinstance(args['content'], str):
        raise ValueError('recovery requires the recorded immutable inline submission')
    content = args['content']
    frozen = [p for p in (task/'.task_results').glob('*.submitted.json')
              if p.read_bytes() == content.encode('utf-8')]
    if not frozen:
        raise ValueError('matching frozen submission is missing')
    value = json.loads(content)
    source_id = value.get('candidate_source_id', '')
    if not isinstance(source_id, str) or not source_id.startswith('source:') or len(source_id) != 71:
        raise ValueError('recorded source handoff required')
    source_hash = source_id[7:]
    if any(c not in '0123456789abcdef' for c in source_hash):
        raise ValueError('invalid recorded source hash')
    source = None
    source_proof = None
    for event in events:
        if event['kind'] != 'tool_completed':
            continue
        done = event['data']
        result = done.get('result', {})
        if result.get('ok') is not True:
            continue
        name = done['call']['function']['name']
        if name == 'write_file' and result.get('sha256') == source_hash:
            text = json.loads(done['call']['function']['arguments']).get('content')
            if not isinstance(text, str) or digest(text) != source_hash:
                raise ValueError('source write receipt is corrupted')
            source, source_proof = text, dict(tool_call_id=done['call_id'], sha256=source_hash)
        if name == 'run_python':
            for saved in result.get('saved_files', []):
                if saved.get('sha256') != source_hash:
                    continue
                identifier = saved['artifact_id']
                basename = identifier.removeprefix('execution:')
                if not identifier.startswith('execution:') or '/' in basename or '\\' in basename or ':' in basename:
                    raise ValueError('invalid immutable export receipt')
                path = task/'.task_results'/basename
                text = path.read_bytes().decode('utf-8')
                if digest(text) != source_hash:
                    raise ValueError('immutable source export is corrupted')
                source, source_proof = text, dict(tool_call_id=done['call_id'], artifact_id=identifier, sha256=source_hash)
    if source is None:
        raise ValueError('no completed write/export proves the requested source')
    return dict(start=start, value=value, source=source, source_hash=source_hash,
                source_proof=source_proof, frozen_submission=str(frozen[0]),
                receipt=dict(path='submissions/'+digest(content)[:24]+'.json', sha256=digest(content),
                             frozen_path=str(frozen[0])))


def recover_run(source, destination=None, *, check=False):
    source = Path(source).resolve()
    project = Path(__file__).resolve().parents[1]
    if (source/'search/owner.lock').exists():
        raise ValueError('stop the owning experiment before recovery')
    if (source/'test').exists():
        raise ValueError('cannot repair an already tested output')
    config = load_json(source/'search_config.json')
    history = records(source/'search/facts.jsonl')
    manifests = [r['data'] for r in history if r['kind'] == 'manifest']
    if manifests != [config] or Path(config['run_dir']).resolve() != source/'search':
        raise ValueError('frozen configuration does not match the failed run')
    reason = load_json(source/'search/result.json').get('reason', '')
    if 'submission infrastructure failed:' not in reason or 'No such file or directory' not in reason:
        raise ValueError('not a recorded missing-source submission failure')
    done = {r['data']['call_id'] for r in history if r['kind'] == 'model_response'}
    starts = [r['data'] for r in history if r['kind'] == 'model_start' and r['data']['call_id'] not in done]
    if len(starts) != 1 or starts[0]['role'] != 'planner':
        raise ValueError('one recorded pending Planner task required')
    started = starts[0]
    relative_task = Path('search/agent_tasks')/started['call_id'].replace(':', '_')
    proof = pending_handoff(source/relative_task)
    check_source(proof['source'], require_research=bool(config.get('common_start_probe')))
    if proof['source_hash'] not in reason:
        raise ValueError('missing file does not match the frozen source handoff')
    requests = {r['seq'] for r in history if r['kind'] == 'provider_request'}
    responses = {r['data'].get('request_seq') for r in history if r['kind'] == 'provider_response'}
    if requests-responses:
        raise ValueError('unknown model response cannot be repeated during offline recovery')
    updated, changes = [], []
    for old in config['implementation_source_manifest']:
        path = Path(old['path']).resolve()
        relative = path.relative_to(project).as_posix()
        frozen = source/'search/runtime_snapshot'/relative
        if not frozen.is_file() or file_hash(frozen) != old['sha256']:
            raise ValueError('original runtime snapshot is missing or changed: '+relative)
        now = receipt(path)
        if now['sha256'] != old['sha256']:
            if relative not in REPAIRABLE:
                raise ValueError('unrelated implementation changed: '+relative)
            changes.append(dict(path=relative, before=old['sha256'], after=now['sha256']))
        updated.append(now)
    for name in ('submission_recovery.py',):
        entry = receipt(project/'cef'/name)
        if not any(item['path'] == entry['path'] for item in updated):
            updated.append(entry)
    if check:
        return dict(status='recoverable', role='planner', turn=proof['start']['turn'],
                    source_hash=proof['source_hash'], model_calls=0, changed_implementation=changes)
    destination = Path(destination).resolve() if destination else source.with_name('continued_source_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    if destination.parent != source.parent or destination.exists() or destination == source:
        raise ValueError('repair requires a new sibling run directory')
    if any(p.is_symlink() for p in source.rglob('*')):
        raise ValueError('recovery does not follow symlinks')
    new_config = copy.deepcopy(config)
    new_config.update(run_dir=str(destination/'search'), implementation_source_manifest=updated)
    validate(new_config, formal=not config.get('diagnostic_run', False))
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns('owner.lock','__pycache__'))
    (destination/'search/runtime_snapshot').rename(destination/'search/runtime_snapshot_before_source_repair')
    for event in history:
        if event['kind'] == 'manifest':event['data'] = new_config
    _atomic(destination/'search/facts.jsonl', ''.join(canonical(e)+'\n' for e in history))
    _atomic(destination/'search_config.json', canonical(new_config))
    from .cli import freeze_runtime
    freeze_runtime(new_config['run_dir'], new_config)
    from .alternating import AlternatingEngine
    from .tool_agents import validate_algorithm_submission
    engine = AlternatingEngine(new_config, None)
    h = engine.archive.source(proof['source'])
    if h != proof['source_hash']:
        raise ValueError('recovered source hash changed')
    try:
        validated = validate_algorithm_submission(engine, 'planner', started['payload'], proof['value'])
    except (ValueError, TypeError, KeyError, SyntaxError, AssertionError) as error:
        # Preserve the model's actual submission. Other validation mistakes are
        # feedback for its next response, never host-authored replacement fields.
        validated = dict(accepted=False, error=type(error).__name__+': '+str(error))
    task = destination/relative_task
    session = Archive(task/'session')
    result = dict(validated, ok=validated['accepted'], receipt=dict(proof['receipt'],
                  frozen_path=str(task/'.task_results'/Path(proof['frozen_submission']).name)))
    call = proof['start']
    session.add('tool_completed', dict(turn=call['turn'], call_id=call['call_id'], call=call['call'], result=result))
    messages = copy.deepcopy(session.of('messages')[-1])
    messages.append(dict(role='tool', tool_call_id=call['call_id'], content=canonical(result)))
    session.add('messages', messages)
    if validated['accepted']:
        session.add('submitted', dict(call_id=call['call_id'], value=validated['value']))
    provenance = dict(source_run=str(source), source_config=receipt(source/'search_config.json'),
                      source_journal=receipt(source/'search/facts.jsonl'), changed_implementation=changes,
                      source_hash=h, source_proof=proof['source_proof'], pending_task=str(relative_task),
                      repaired_tool_call=call['call_id'], model_calls=0,
                      submission_accepted=validated['accepted'], validation_error=validated.get('error'),
                      policy='Explicit source-registration repair; original run, model responses, experiments and failed evidence preserved.')
    session.add('source_handoff_repaired', provenance)
    engine.archive.add('source_handoff_repaired', provenance)
    # Adopt the accepted task through the ordinary role boundary and finish hook.
    # A model request here is a recovery defect: only recorded responses are usable.
    class OfflineModel:
        config = new_config
        archive = engine.archive
        def call(self, *args, **kwargs):raise AssertionError('offline recovery cannot request a model')
        def native_turn(self, *args, **kwargs):raise AssertionError('offline recovery cannot request a model')
    engine.model = OfflineModel()
    if validated['accepted']:
        engine.request('planner', started['payload'], started['call_id'])
    else:
        from .tool_session import TaskPaused
        pause=engine.archive.root/'pause.request'
        prior_pause=pause.read_bytes() if pause.exists() else None
        _atomic(pause,'offline recovery boundary; no new model request')
        try:
            try:engine.request('planner', started['payload'], started['call_id'])
            except TaskPaused:pass
            else:raise RuntimeError('rejected submission unexpectedly completed during recovery')
        finally:
            if prior_pause is None:pause.unlink(missing_ok=True)
            else:_atomic(pause,prior_pause)
    _atomic(destination/'source_repair_provenance.json', canonical(provenance))
    _atomic(destination/'source_repair_ready.json', canonical(dict(status='ready_to_resume', run=str(destination),
                                                                model_calls=0, repaired_source=h,
                                                                submission_accepted=validated['accepted'],
                                                                next_model_turn=call['turn']+1 if not validated['accepted'] else None,
                                                                validation_error=validated.get('error'))))
    return destination
