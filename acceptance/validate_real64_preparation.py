"""Prepare all 64 actually submitted cases in isolation; no model or search calls."""
import sys,json,shutil,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef_wsl_session import NativeBackendSession
from cef.integrated_data import IntegratedDataProvider,validate_rows
from cef.recipes import normalize_rules
from cef.data import receipt
DATA=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677/rounds/001/data'
OUT=ROOT/'acceptance/reference_lifecycle_20261108/full64';OUT.mkdir(parents=True,exist_ok=True)
shutil.copytree(DATA/'generated',OUT/'generated',dirs_exist_ok=True)
settings=json.loads((DATA/'stage.json').read_text())['settings']
plan=json.loads((DATA/'dispatch.json').read_text());rules=normalize_rules(json.loads((DATA/'proposal.json').read_text()))
by_version={r['version']:r for r in rules}
provider=IntegratedDataProvider(settings,None)
start=time.monotonic()
with NativeBackendSession():
    def prepare(item):return provider.prepare_case(OUT,item,by_version[item['rule_version']],settings)
    with ThreadPoolExecutor(max_workers=settings['reference_workers']) as pool:
        rows=[]
        for row in pool.map(prepare,plan):
            rows.append(row)
            if len(rows)%8==0:print('Real64 preparation',len(rows),'/64',flush=True)
    validate_rows(rows)
    with patch('cef.integrated_data.independent_reference',side_effect=AssertionError('completed reference must be reused')):
        reused=[prepare(item) for item in plan]
    assert reused==rows
report=dict(passed=True,count=len(rows),model_requests=0,reference_workers=settings['reference_workers'],
            elapsed_s=time.monotonic()-start,reuse_without_reference_or_model_calls=True,
            input_proposal=receipt(DATA/'proposal.json'),rows=rows)
(OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print('All64 passed; cold resume reused all64; elapsed',round(report['elapsed_s'],2),flush=True)
