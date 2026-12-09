"""Offline replay of the exact pending geometry; no model or full search."""
from pathlib import Path
import json
import shutil
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cef.instance_design import generate_coordinates
from cef.reference_scip import solve_tsp_reference
from cef.reference_jobs import validate_reference

source=ROOT/'experiments/cef_alternating/tsp_s2025_20261101_231200_858822_recovered_20261102_204921/rounds/005/data'
folder=ROOT/'acceptance/scip_replay_20261103';folder.mkdir(exist_ok=True)
config=json.loads((source/'design_config.json').read_text())
proposal=source/'iteration_000'
p=np.asarray(generate_coordinates((proposal/'generator.py').read_text(),json.loads((proposal/'parameters.json').read_text()),
    config['n_cities'],config['instance_seeds'][40],config['generator_seconds']))
d=np.linalg.norm(p[:,None]-p[None,:],axis=2)
checkpoint=folder/'supplement_0040.json'
shutil.copyfile(proposal/'reference_work/supplement_0040.json',checkpoint)
np.savez(folder/'supplement_0040.npz',coordinates=p,distance_matrix=d)
start=time.monotonic()
result=solve_tsp_reference(d,seconds=180,gap_pct=config['reference_gap_pct'],checkpoint_path=checkpoint)
validate_reference(d,result,config['reference_gap_pct'])
(folder/'result.json').write_text(json.dumps(dict(result=result,wall_seconds=time.monotonic()-start),indent=2),encoding='utf-8',newline='\n')
print(json.dumps({k:result[k] for k in ('objective','lower_bound','bound_gap_pct','seconds','imported_cuts','optimize_calls')}))
