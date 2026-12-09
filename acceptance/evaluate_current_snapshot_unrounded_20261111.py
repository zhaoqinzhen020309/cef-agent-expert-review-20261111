"""Run the existing snapshot evaluator with the user-requested historical metric."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
template=ROOT/'acceptance/evaluate_current_snapshot_20261110.py'
source=template.read_text(encoding='utf-8')
source=source.replace('from cef.data import audit_test,TSPLIB_METRIC',
    'from cef.data import audit_test,UNROUNDED_TSPLIB_METRIC as TSPLIB_METRIC')
source=source.replace("test=json.loads((RUN/'test_config.json').read_text(encoding='utf-8'))",
    "test=json.loads((ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_143950_702029_recovered_20261108_223606/test_config.json').read_text(encoding='utf-8'))")
source=source.replace("'starting_solver_tsplib29_'","'starting_solver_tsplib29_unrounded_'")
assert 'UNROUNDED_TSPLIB_METRIC as TSPLIB_METRIC' in source
exec(compile(source,str(__file__),'exec'))
