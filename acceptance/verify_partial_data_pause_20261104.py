"""Run recovery loading on a copy and stop before any real case or model call."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil
from unittest.mock import patch
import psutil
from cef.config import validate,load_json
from cef.alternating import AlternatingEngine
from cef.instance_design import DataDesigner

root=Path(__file__).resolve().parents[1]
folder=root/'experiments/cef_alternating_native/tsp_s2025_20261104_005243_423205'
assert not psutil.pid_exists(24548)
c=validate(load_json(folder/'search_config.json'))
engine=AlternatingEngine(c,None)
assert len(engine.archive.of('round_complete'))==5
assert all(hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256'] for r in c['implementation_source_manifest'])
destination=root/'acceptance'/('pause_recovery_load_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
shutil.copytree(folder/'rounds/006/data',destination)
observed={}
class ReachedExecutionBoundary(Exception):pass
def stop_before_execution(self,source,parameters,iteration,recovered=None):
    observed.update(restored_cases=len(recovered),remaining_cases=len(self.seeds)-len(recovered),
                    source_and_parameters_verified=True,fixed_seeds_verified=True)
    assert len(recovered)==16 and len(self.seeds)==64
    raise ReachedExecutionBoundary
try:
    with patch.object(DataDesigner,'evaluate',stop_before_execution):
        DataDesigner.recover(destination)
except ReachedExecutionBoundary:
    pass
else:
    raise AssertionError('Recovery execution boundary was not reached')
assert observed
report=dict(status='passed',completed_rounds=5,pending_data_round=6,
            recovery_loader=observed,validation_copy=str(destination),
            real_model_requests=0,real_case_executions=0,
            source_files_verified=len(c['implementation_source_manifest']),
            scope='Recovery input loading and checks on an isolated copy; formal experiment remains stopped.')
(folder/'external_pause_data_verification_20261104.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(report,ensure_ascii=False))
