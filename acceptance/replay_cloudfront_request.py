"""Replay exactly the failed model exchange in an isolated metered acceptance folder."""
import sys,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.cli import load_env
from cef.model import Model
from cef.store import Archive
from cef.ledger import BudgetLedger
run=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677'
c=json.loads((run/'search_config.json').read_text())
requests=[]
for line in (run/'data_agent/facts.jsonl').open(encoding='utf-8'):
    if '"kind": "provider_request"' in line:requests.append(json.loads(line)['data'])
request=requests[-1]
load_env(ROOT/'.env')
out=ROOT/'acceptance/cloudfront_turn45_replay'
if (out/'result.json').exists():raise RuntimeError('replay already recorded; do not repeat silently')
archive=Archive(out);ledger=BudgetLedger(archive,{},enforce_limits=False)
model=Model(dict(c,model_sampling=request['request_parameters'].get('model_sampling',c['alternating_data_config'].get('model_sampling',c['model_sampling']))),archive,ledger)
# Use the exact sampling fields the actual failed native exchange used.
params=request['request_parameters']
model.config['model_sampling']={k:params[k] for k in ('temperature','top_p','reasoning_effort') if k in params}
if params.get('extra_body'):model.config['model_sampling'].update(params['extra_body'])
model.config['tool_max_output_tokens']=params['max_tokens']
result=dict(original_run=str(run),original_role=request['role'],requests=1)
try:
    reply=model.exchange(request['messages'],params['tools'],request['role'])
    result.update(passed=True,finish_reason=reply['finish_reason'],tool_names=[x['function']['name'] for x in reply['message'].get('tool_calls',[])])
except Exception as e:result.update(passed=False,error=str(e),error_type=type(e).__name__)
result['charges']=archive.of('charge')
(out/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(json.dumps({k:v for k,v in result.items() if k!='charges'},ensure_ascii=False))
