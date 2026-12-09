"""CVRP: edit CONFIG here; each invocation runs one round."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = dict(
    model='deepseek-flash',
    endpoint='https://api.deepseek.com',
    api_key_env='apikey',
    seed=2025,
    data_seed=2025,
    workers=8,
    solver_seconds=60,
    test_seconds=60,
    default_nodes=100,  # Includes depot; Data Agent may choose other sizes.
    reference_iterations=1000,
    reference_seconds=10,
    output_dir=ROOT/'experiments/cef_cvrp',
)

if __name__ == '__main__':
    from scripts.cef_cvrp_launcher import main
    raise SystemExit(main(CONFIG))
