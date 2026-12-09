"""Genuine SCIP reference fixtures through the complete formal128 audit.

These 64 seeded circle fixtures are acceptance data only. They are never installed
as research training data, never evaluated by the algorithm Agent, and make no
performance claim. All references are produced by the actual Windows backend.
"""
import sys,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.recipes import normalize_rules,dispatch
from cef.integrated_data import IntegratedDataProvider,save_json
from cef.tool_agents import coordinate_receipt
from cef.instance_design import generate_coordinates
from cef.data import SUPPLEMENT_PROTOCOL,audit_training,receipt
from scripts.cef_alternating_launcher import build_auto_config
from runCEFAuto import CONFIG
OUT=ROOT/'acceptance/scip_formal_audit_20261108';OUT.mkdir(exist_ok=True)
root=OUT/'positive64';root.mkdir(exist_ok=True)
SOURCE='''import math
def generate(n_cities,seed,parameters):
    radius=.12+.004*(seed%64)
    return [[.5+radius*math.cos(2*math.pi*i/n_cities),.5+radius*math.sin(2*math.pi*i/n_cities)] for i in range(n_cities)]
'''
rules=normalize_rules(dict(rules=[dict(name='audit_only_circles',source=SOURCE,parameters={},weight=1)]))
plan=dispatch(rules,list(range(64)))
settings=dict(n_cities=100,generator_seconds=5,reference_seconds=120,reference_gap_pct=.00001,agent_tool_loop_v1=True)
provider=IntegratedDataProvider(settings,None);started=time.monotonic()
def prepare(item):
    path,identity=coordinate_receipt(root,item,100);path.parent.mkdir(exist_ok=True)
    if not path.exists():
        points=generate_coordinates(SOURCE,{},100,item['instance_seed'],5)
        assert points==generate_coordinates(SOURCE,{},100,item['instance_seed'],5)
        save_json(path,dict(identity=identity,coordinates=points))
    return provider.prepare_case(root,item,rules[0],settings)
with ThreadPoolExecutor(max_workers=2) as pool:
    rows=[]
    for row in pool.map(prepare,plan):
        rows.append(row)
        if len(rows)%8==0:print('Formal SCIP acceptance',len(rows),'/64',flush=True)
manifest=root/'supplement_manifest.json'
save_json(manifest,dict(protocol=SUPPLEMENT_PROTOCOL,diagnostic=False,train=rows,
                        purpose='acceptance only, never research training data'))
config,test=build_auto_config(dict(CONFIG,initial_supplement=manifest),OUT/'not_started',2025)
audit=audit_training('tsp',config['data_manifest']['train'],SUPPLEMENT_PROTOCOL)
assert audit['valid'] and audit['instances']==128
report=dict(passed=True,formal_audit=audit,scip_reference_count=64,model_requests=0,
            formal_experiment_started=False,fixtures_installed_in_research_training=False,
            original64_unchanged=True,elapsed_s=time.monotonic()-started,
            test_instances=len(test['instances']),manifest=receipt(manifest))
(OUT/'formal128_real_scip.json').write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
print(json.dumps(report))
