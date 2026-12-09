"""Replay the actual failed reference input, without any model request."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cef.reference_windows import solve_tsp_reference
from cef.reference_jobs import validate_reference

root=Path(__file__).resolve().parents[1]
old=root/'experiments/reference_work_windows/27a6ef814752559d/b713ce9170960c8913132e47'
request=json.loads((old/'request_000.json').read_text(encoding='utf-8'))
out=root/'acceptance/scip_pseudo_20261108'
out.mkdir(exist_ok=True)
result=solve_tsp_reference(request['matrix'],seconds=300,checkpoint_path=out/'work.json',console=True)
validate_reference(request['matrix'],result,request['gap_pct'])
(out/'real_failed_case_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8',newline='\n')
print('Actual failed case reference validated',flush=True)
