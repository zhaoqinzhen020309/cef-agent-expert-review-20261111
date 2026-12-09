"""Real-process smoke check for the external monitor; no real model or solver."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile
import time

root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryDirectory(prefix='cef_pause_monitor_') as name:
    folder=Path(name);(folder/'search').mkdir()
    fixture=folder/'runCEFAuto.py'
    fixture.write_text('''from pathlib import Path
import json,os,time
p=Path(__file__).parent/'search'
(p/'owner.lock').write_text(str(os.getpid()))
seq=0
def add(kind,**data):
 global seq
 with (p/'facts.jsonl').open('a',encoding='utf-8') as f:
  f.write(json.dumps(dict(seq=seq,kind=kind,data=data))+'\\n');f.flush();os.fsync(f.fileno())
 seq+=1
add('training_epoch',round=5)
time.sleep(1)
add('model_start',call_id='pending')
add('release',id='epoch_5:incumbent')
time.sleep(.5)
add('model_response',call_id='pending')
add('execution_start',execution_id='case')
add('release',id='epoch_5:incumbent')
time.sleep(.5)
add('execution',execution_id='case',valid=True)
add('measurement',measurement_id='epoch_5:incumbent:P',valid=True)
add('release',id='epoch_5:incumbent')
time.sleep(3)
(p/'should_not_reach').write_text('unexpected next phase')
''',encoding='utf-8',newline='\n')
    child=subprocess.Popen([sys.executable,str(fixture)],creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        deadline=time.monotonic()+10
        while not (folder/'search/facts.jsonl').exists():
            if time.monotonic()>deadline:raise TimeoutError('Fixture startup')
            time.sleep(.01)
        result=subprocess.run([sys.executable,'-u',str(root/'acceptance/monitor_pause_20261104.py'),str(folder),str(child.pid)],capture_output=True,text=True,timeout=15,encoding='utf-8')
        assert result.returncode==0,result.stdout+result.stderr
        assert 'model request pending' in result.stdout,result.stdout
        assert 'executions pending' in result.stdout,result.stdout
        receipt=json.loads((folder/'external_pause_20261104.json').read_text(encoding='utf-8'))
        assert receipt['status']=='stopped_at_committed_checkpoint'
        assert child.wait(timeout=3)!=0
        assert not (folder/'search/should_not_reach').exists()
        print('Real-process pause smoke passed: pending model/execution deferred; committed checkpoint stopped before next phase.')
    finally:
        if child.poll() is None:child.kill();child.wait()
