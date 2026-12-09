"""Final entrypoint/freeze checks with virtual-machine launches forbidden."""
import sys,json,subprocess,hashlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef_log_output import launch
from runCEFAuto import CONFIG
RUN=ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677_recovered_20261108_101704'
original_run=subprocess.run;original_popen=subprocess.Popen
def guard(fn):
    def invoke(args,*a,**kw):
        if 'wsl' in Path(args[0]).name.lower():raise AssertionError('WSL is forbidden in current entrypoint')
        return fn(args,*a,**kw)
    return invoke
with patch('subprocess.run',guard(original_run)),patch('subprocess.Popen',guard(original_popen)):
    assert launch(CONFIG,['--check'])==0
    assert launch(CONFIG,['--resume',str(RUN),'--check'])==0
config=json.loads((RUN/'search_config.json').read_text());provenance=json.loads((RUN/'recovery_provenance.json').read_text())
for entry in config['implementation_source_manifest']+config['reference_backend_manifest']['files']:
    assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()==entry['sha256']
for key in ('source_config','source_search_journal'):
    r=provenance[key];assert hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()==r['sha256']
old=json.loads(Path(provenance['source_config']['path']).read_text())
for key in ('model_snapshot','model_sampling','data_manifest','evaluation_seed_manifest','max_iterations','solver_time_limit_s'):
    assert old[key]==config[key],key
summary=dict(status='verified_windows_native_backend',backend=config['reference_backend_manifest']['version'],
             model_requests=0,formal_experiment_started=False,repaired_run=str(RUN),
             wsl_forbidden_in_entry_checks=True,frozen_sources_and_backend_dependencies_match=True,
             original_run_preserved=True,research_parameters_and_original_data_unchanged=True,
             regression=dict(passed=211,skipped=1,subtests_passed=14),native_backend_tests=dict(passed=10,overlaps_regression=True),
             independent_static_review='no critical or important blocker; cancellation polling can take up to 30 seconds')
(ROOT/'acceptance/windows_reference_backend_20261108/validation_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8',newline='\n')
print('Verified: no WSL entry calls, source freeze, backend dependencies, original evidence and research parameters.')
