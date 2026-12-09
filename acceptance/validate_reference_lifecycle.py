"""Real local startup/idle/concurrent-reference checks. No LLM or formal search."""
import json,sys,subprocess,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef_wsl_session import NativeBackendSession
from cef.reference_native import ensure_backend_ready
from cef.reference_jobs import independent_reference,validate_reference
from cef.tool_agents import coordinate_receipt
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677'
OUT=ROOT/'acceptance/reference_lifecycle_20261108';OUT.mkdir(exist_ok=True)
report=dict(model_requests=0,cold_starts=[],references=[])
for i in range(3):
    subprocess.run(['wsl.exe','--shutdown'],check=True,capture_output=True,timeout=30)
    start=time.monotonic();ensure_backend_ready()
    with NativeBackendSession():
        if i==2:
            time.sleep(12)
            ensure_backend_ready()
    report['cold_starts'].append(dict(index=i+1,passed=True,seconds=time.monotonic()-start))
    print('Cold startup',i+1,'passed',flush=True)
data=RUN/'rounds/001/data';plan=json.loads((data/'dispatch.json').read_text())
def check(item):
    path,identity=coordinate_receipt(data,item,100);record=json.loads(path.read_text())
    assert record['identity']==identity
    xy=np.asarray(record['coordinates']);matrix=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
    r=independent_reference(matrix,30,.00001,OUT/item['id']/'reference_work.json',max_slices=1)
    validate_reference(matrix,r,.00001)
    return dict(id=item['id'],cities=len(xy),objective=r['objective'],bound_gap_pct=r['bound_gap_pct'],seconds=r['seconds'],passed=True)
with NativeBackendSession():
    with ThreadPoolExecutor(max_workers=2) as pool:report['references']=list(pool.map(check,plan[:2]))
    ensure_backend_ready()
report['wslconfig']=(Path.home()/'.wslconfig').read_text()
(OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
