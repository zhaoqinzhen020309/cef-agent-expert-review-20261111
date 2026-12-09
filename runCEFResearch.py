"""New experiment branch: fixed initial baseline, dynamic multi-size challenges."""
import copy
from pathlib import Path
from runCEFAuto import CONFIG as PREVIOUS_CONFIG

ROOT=Path(__file__).resolve().parent
BRANCH=ROOT/'experiments/cef_relative_baseline/branch_20261116'
CONFIG=copy.deepcopy(PREVIOUS_CONFIG)
CONFIG.update(
    model='deepseek-flash',
    solver_submission_v1=True,
    workers=8,
    seeds=[2025],
    data_seed=2025,
    initial_solver=BRANCH/'initial_solver.py',
    branch_provenance=BRANCH/'provenance.json',
    historical_comparison_sources=[BRANCH/'previous_parent.py'],
    training_protocol='relative_baseline_dynamic_v1',
    training_city_counts=[100,500,1000],
    external_suite='TSPLIB60',
    baseline_benchmark=None,
    output_dir=ROOT/'experiments/cef_relative_baseline',
    rounds=None,  # One round; --next continues, --auto RUN --until 10 completes ten.
)

if __name__=='__main__':
    from cef_log_output import launch
    raise SystemExit(launch(CONFIG))
