"""Pause a known partial data stage whose recovery is supported by DataDesigner."""
from pathlib import Path
import hashlib
import json
import os
import time
import psutil
from acceptance.monitor_pause_20261104 import Journal,write_json

root=Path(__file__).resolve().parents[1]
folder=root/'experiments/cef_alternating_native/tsp_s2025_20261104_005243_423205'
pid=24548
process=psutil.Process(pid)
if int((folder/'search/owner.lock').read_text())!=pid:raise ValueError('Owner mismatch')
if not any('runCEFAuto.py' in s for s in process.cmdline()):raise ValueError('Unexpected owner')
created=process.create_time();suspended=False
try:
    process.suspend();suspended=True
    main=Journal(folder/'search/facts.jsonl');main.refresh()
    if main.buffer:raise ValueError('Main journal append in progress')
    starts={r['data']['call_id'] for r in main.rows if r['kind']=='model_start'}
    responses={r['data']['call_id'] for r in main.rows if r['kind'] in ('model_raw_response','model_response')}
    if starts-responses:raise ValueError('Main model response pending')
    executions={r['data']['execution_id'] for r in main.rows if r['kind'] in ('execution','probe_execution')}
    issued={r['data']['execution_id'] for r in main.rows if r['kind']=='execution_start'}
    if issued-executions:raise ValueError('Algorithm execution pending')
    completed=[r for r in main.rows if r['kind']=='round_complete']
    assert len(completed)==5
    data=folder/'rounds/006/data';journal=Journal(data/'facts.jsonl');journal.refresh()
    if journal.buffer:raise ValueError('Data journal append in progress')
    proposals=[r['data']['response'] for r in journal.rows if r['kind']=='data_model_response']
    assert len(proposals)==1
    proposal=proposals[0];iteration=data/'iteration_000'
    assert (iteration/'generator.py').read_text(encoding='utf-8')==proposal['generator_source']
    assert json.loads((iteration/'parameters.json').read_text(encoding='utf-8'))==proposal['parameters']
    manifest=next(r['data'] for r in journal.rows if r['kind']=='data_design_manifest')
    calibration=(data/'calibration_solver.py').read_text(encoding='utf-8-sig')
    assert Path(manifest['solver']['path']).read_text(encoding='utf-8-sig')==calibration
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha(manifest['solver']['path'])==manifest['solver']['sha256']
    rows=[json.loads(p.read_text(encoding='utf-8')) for p in (iteration/'case_results').glob('*.json')]
    for row in rows:
        assert row['valid'],row
        for artifact in [row['row'],row['row']['reference_record'],*row['row']['source'].values()]:
            assert sha(artifact['path'])==artifact['sha256'],artifact['path']
    workers=[];hosts=[]
    for child in process.children(recursive=True):
        if not child.is_running():continue
        if Path(child.exe()).resolve()==Path(os.environ['WINDIR']+'/System32/conhost.exe').resolve():
            hosts.append(child.pid);continue
        if not any(str(root/'cef/worker.py').lower()==s.lower() for s in child.cmdline()):
            raise ValueError('Unexpected active subprocess: '+str(child.pid))
        workers.append(child)
    for stream_path in (main.path,journal.path):
        with stream_path.open('r+b') as stream:os.fsync(stream.fileno())
    receipt=dict(status='selected_saved_data_checkpoint',pid=pid,create_time=created,
        completed_rounds=5,pending_data_round=6,model_response_saved=True,
        completed_data_cases=len(rows),unfinished_data_cases=64-len(rows),
        in_progress_workers_at_stop=[p.pid for p in workers],console_hosts=hosts,
        recovery='DataDesigner.recover reuses atomic case_results and measures missing fixed seeds; no new data model request.',
        source_modified=False,stopped_at=time.time(),
        resume_command='python -u .\\runCEFAuto.py --resume "'+str(folder)+'"')
    destination=folder/'external_pause_data_20261104.json'
    write_json(destination,receipt)
    process.kill();process.wait(timeout=15);suspended=False
    _,alive=psutil.wait_procs(workers,timeout=10)
    if alive:raise RuntimeError('Worker cleanup incomplete: '+str([p.pid for p in alive]))
    receipt['status']='stopped_at_saved_data_checkpoint'
    write_json(destination,receipt)
    print(json.dumps(receipt,ensure_ascii=False))
finally:
    if suspended and process.is_running():process.resume()
