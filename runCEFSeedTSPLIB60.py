"""Independently evaluate the frozen CEF v1.0 starting solver."""
import argparse
import json
from pathlib import Path

from cef.cli import claim_owner
from cef.data import TSPLIB_METRIC, audit_test
from cef.round_benchmark import evaluate_snapshot
from cef.store import Archive, canonical
from cef.task_tools import _atomic
from runCEFOvernightV1 import benchmark_metrics


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = ROOT / 'experiments/cef_v1_trial/s2025_20261124_224530_297183'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    config = json.loads((run / 'search_config.json').read_text(encoding='utf-8'))
    test = json.loads((run / 'test_config.json').read_text(encoding='utf-8'))
    rows = test['instances']
    if (len(rows) != 60 or test['test_repeats'] != 1 or
            test['evaluation_seeds'] != {row['id']+':0': 2025 for row in rows} or
            any(row.get('evaluation_metric') != TSPLIB_METRIC for row in rows) or
            config['solver_time_limit_s'] != 60 or config['evaluation_workers'] != 8):
        parser.error('expected the frozen TSPLIB60 original-distance profile (2025, 60s, 8 workers)')
    audit_test('tsp', rows)
    archive = Archive(run / 'search', read_only=True)
    initial = [row['source_hash'] for row in archive.of('candidate') if row['candidate_id'] == 'warm_start']
    source_hash = config['warm_start_receipt']['sha256']
    if initial != [source_hash]:
        parser.error('frozen starting solver does not match the run ledger')
    source = archive.read_source(source_hash)
    output_root = ROOT / 'experiments/cef_seed_tsplib60'
    output = output_root / run.name / source_hash
    if (output_root.resolve() != output_root or output.resolve() != output or
            output.is_relative_to(run) or run.is_relative_to(output)):
        parser.error('output must be an independent directory outside the historical run')
    print(f'TSPLIB60 | seed=2025 | 60 s/case | 8 workers\nSource: {source_hash}\nOutput: {output}', flush=True)
    if args.dry_run:
        return 0
    output.mkdir(parents=True, exist_ok=True)
    lease = claim_owner(output)
    try:
        result = evaluate_snapshot(source, config, test, output, retry_interrupted=True)
        metrics = benchmark_metrics(result, test)
        _atomic(output / 'metrics.json', canonical(dict(benchmark='TSPLIB60', source_hash=source_hash, **metrics)))
    finally:
        lease.unlink()
    print(f'Metrics: {output / "metrics.json"} | mean_gap_pct={metrics["mean_gap_pct"]}', flush=True)
    return 0 if metrics['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
