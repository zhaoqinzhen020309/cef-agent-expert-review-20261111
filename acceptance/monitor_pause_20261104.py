"""External checkpoint monitor. Does not change the running frozen implementation."""
import argparse
import json
import os
import re
from pathlib import Path
import time
import psutil


class Journal:
    def __init__(self,path):
        self.path=Path(path);self.position=0;self.buffer=b'';self.rows=[]
    def refresh(self):
        if not self.path.exists():return []
        with self.path.open('rb') as stream:
            stream.seek(self.position);chunk=stream.read();self.position=stream.tell()
        self.buffer+=chunk
        lines=self.buffer.split(b'\n');self.buffer=lines.pop()
        new=[]
        for line in lines:
            row=json.loads(line)
            if row['seq']!=len(self.rows):raise ValueError('Journal sequence mismatch')
            self.rows.append(row);new.append(row)
        return new


def ready(rows):
    starts={r['data']['execution_id'] for r in rows if r['kind']=='execution_start'}
    done={r['data']['execution_id'] for r in rows if r['kind'] in ('execution','probe_execution')}
    if starts-done:return False,'executions pending'
    calls={r['data']['call_id'] for r in rows if r['kind']=='model_start'}
    responses={r['data']['call_id'] for r in rows if r['kind'] in ('model_raw_response','model_response')}
    if calls-responses:return False,'model request pending'
    data_starts={r['data']['round'] for r in rows if r['kind']=='data_round_start'}
    data_done={r['data']['round'] for r in rows if r['kind']=='data_round_complete'}
    if data_starts-data_done:return False,'data stage pending'
    if not any(r['kind']=='training_epoch' for r in rows):return False,'no saved epoch'
    return True,'all issued executions and model responses committed'


def boundary(row):
    kind=row['kind'];data=row['data']
    return (kind=='round_complete' or
            kind=='action_complete' and data.get('action') in ('revise','advance_round') or
            kind=='release' and re.fullmatch(r'(epoch_\d+:incumbent|step_\d+)',str(data.get('id',''))) is not None)


def write_json(path,value):
    temporary=path.with_suffix('.tmp')
    with temporary.open('w',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n');stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)


def monitor(folder,pid):
    folder=Path(folder).resolve();search=folder/'search'
    lock=search/'owner.lock'
    if int(lock.read_text())!=pid:raise ValueError('Run owner mismatch')
    process=psutil.Process(pid);created=process.create_time()
    if not any('runCEFAuto.py' in part for part in process.cmdline()):raise ValueError('Unexpected process command')
    journal=Journal(search/'facts.jsonl');initial=journal.refresh()
    seen=initial[-1]['seq'] if initial else -1
    heartbeat=0
    print(f'Monitor | pid={pid} | waiting for committed evaluation/action boundary',flush=True)
    while process.is_running():
        new=journal.refresh()
        candidate=next((r for r in reversed(new) if r['seq']>seen and boundary(r)),None)
        if new:seen=new[-1]['seq']
        if candidate:
            process.suspend();suspended=True
            try:
                journal.refresh()
                safe,reason=ready(journal.rows)
                if journal.buffer:safe=False;reason='journal append in progress'
                if process.create_time()!=created:raise ValueError('Process identity changed')
                descendants=[p for p in process.children(recursive=True) if p.is_running()]
                console_path=Path(os.environ['WINDIR'])/'System32/conhost.exe'
                console_hosts=[p for p in descendants if Path(p.exe()).resolve()==console_path.resolve()]
                children=[p for p in descendants if p not in console_hosts]
                if children:safe=False;reason='child process still active'
                if safe:
                    # Flush the already complete append before stopping the idle owner.
                    with journal.path.open('r+b') as stream:os.fsync(stream.fileno())
                    epochs=[r['data'] for r in journal.rows if r['kind']=='training_epoch']
                    rounds=[r['data'] for r in journal.rows if r['kind']=='round_complete']
                    measurements=[r['data'] for r in journal.rows if r['kind']=='measurement']
                    receipt=dict(status='checkpoint_selected',pid=pid,create_time=created,
                        run=str(folder),completed_rounds=len(rounds),current_round=epochs[-1]['round'],
                        trigger=dict(seq=candidate['seq'],kind=candidate['kind'],data=candidate['data']),
                        journal_seq=journal.rows[-1]['seq'],last_measurement=measurements[-1] if measurements else None,
                        outstanding_executions=0,outstanding_model_requests=0,active_children=0,
                        console_hosts=[p.pid for p in console_hosts],
                        source_modified=False,reason=reason,
                        resume_command='python .\\runCEFAuto.py --resume "'+str(folder)+'"')
                    path=folder/'external_pause_20261104.json'
                    write_json(path,receipt)
                    process.kill();process.wait(timeout=15);suspended=False
                    receipt.update(status='stopped_at_committed_checkpoint',stopped_at=time.time())
                    write_json(path,receipt)
                    print(json.dumps(receipt,ensure_ascii=False),flush=True)
                    return receipt
                print('Boundary passed | '+reason+'; continuing monitor',flush=True)
            finally:
                if suspended and process.is_running():process.resume()
        now=time.monotonic()
        if now-heartbeat>=30:
            epochs=[r['data']['round'] for r in journal.rows if r['kind']=='training_epoch']
            starts=sum(r['kind']=='execution_start' for r in journal.rows)
            executions=sum(r['kind'] in ('execution','probe_execution') for r in journal.rows)
            print(f'Monitor | round={epochs[-1] if epochs else 0} | committed={executions} | pending={starts-executions} | last_seq={seen}',flush=True)
            heartbeat=now
        time.sleep(.005)
    raise RuntimeError('Owner exited before monitor selected a checkpoint')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('pid',type=int)
    args=p.parse_args();monitor(args.folder,args.pid)
