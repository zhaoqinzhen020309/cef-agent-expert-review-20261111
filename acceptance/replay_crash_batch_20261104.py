"""Reference-only replay of the user's exact 64 generated instances; no API."""
from pathlib import Path
import sys
import json
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.reference_native import solve_tsp_reference
from cef.reference_jobs import validate_reference
from cef.parallel import completed_tasks


def main():
    folder=ROOT/'acceptance/crash_replay_20261104';out=folder/'references';out.mkdir(exist_ok=True)
    paths=sorted((folder/'instances').glob('*.npz'));start=time.monotonic();results=[]
    def work(path):
        d=np.load(path)['distance_matrix'];r=solve_tsp_reference(d,seconds=180,gap_pct=.00001,checkpoint_path=out/(path.stem+'.work.json'),console=False)
        validate_reference(d,r,.00001)
        (out/(path.stem+'.json')).write_text(json.dumps(r,indent=2),encoding='utf-8',newline='\n')
        return dict(id=path.stem,valid=True,gap=r['bound_gap_pct'],seconds=r['seconds'])
    for path,result in completed_tasks(paths,work,4):
        results.append(result)
        if len(results)%8==0:print(f'Real crash batch {len(results)}/64 | valid={len(results)}',flush=True)
    summary=dict(status='passed',instances=len(results),seconds=time.monotonic()-start,real_model_requests=0,results=sorted(results,key=lambda r:r['id']))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8',newline='\n');print('Reference replay passed',len(results),flush=True)


if __name__=='__main__':main()
