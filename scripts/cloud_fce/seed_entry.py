"""Evaluate the packaged frozen starting solver on the original TSPLIB60 suite."""

import argparse

from cef.cli import claim_owner
from cef.round_benchmark import evaluate_snapshot
from cef.store import canonical, digest
from cef.task_tools import _atomic
from runCEFFCE_TSP import DEFAULT_PROFILE, ROOT, SEED_PATH, _positive_workers, benchmark_metrics, test_binding


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=_positive_workers, default=8)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    profile = dict(DEFAULT_PROFILE, workers=args.workers)
    test = test_binding(profile)
    source = SEED_PATH.read_text(encoding='utf-8')
    out = ROOT / 'experiments' / 'cef_seed_tsplib60' / digest(source)
    if out.resolve() != out:
        raise ValueError('seed benchmark output must be an unlinked project directory')
    print(f'TSPLIB60 frozen seed | 60 s/case | workers={args.workers} | {out}', flush=True)
    if args.dry_run:
        return 0
    out.mkdir(parents=True, exist_ok=True)
    lease = claim_owner(out)
    try:
        config = dict(solver_time_limit_s=profile['seconds'], evaluation_workers=profile['workers'])
        result = evaluate_snapshot(source, config, test, out, retry_interrupted=True, runtime_workers=True)
        metrics = benchmark_metrics(result, test)
        _atomic(out / 'metrics.json', canonical(metrics))
        print(f'Mean Gap%: {metrics["mean_gap_pct"]}', flush=True)
        return 0 if metrics['valid'] else 1
    finally:
        lease.unlink()


if __name__ == '__main__':
    raise SystemExit(main())
