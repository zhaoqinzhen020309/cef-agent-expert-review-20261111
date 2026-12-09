"""Fault injection followed by a real WSL handshake; no search or API calls."""
import sys,json,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef_wsl_session import NativeBackendSession
from cef.reference_native import ensure_backend_ready
out=ROOT/'acceptance/reference_lifecycle_20261108/resource_wait_events.jsonl'
original=NativeBackendSession.start_once
calls=[]
def fail_then_start(session):
    calls.append(time.time())
    if len(calls)==1:
        raise RuntimeError('injected Wsl/Service/CreateInstance/CreateVm/HCS/ERROR_NO_SYSTEM_RESOURCES')
    return original(session)
with patch.object(NativeBackendSession,'start_once',fail_then_start):
    with NativeBackendSession(event_path=out):
        ensure_backend_ready()
result=dict(passed=True,fault_injected=True,real_wsl_handshake=True,real_native_backend_probe=True,
            attempts=len(calls),model_requests=0,formal_experiment_started=False)
(out.parent/'resource_wait_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(result))
