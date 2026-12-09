"""Run and resume a serial suite of independent four-round FCE searches."""

import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import statistics
import subprocess
import sys

import runCEFFCE_TSP as entry
from .cli import claim_owner
from .cloud_results import compare_rulers, historical_rulers, load, print_comparisons, read_cases
from .store import canonical, digest
from .task_tools import _atomic


BUCKETS = ('all', '<200', '200-499', '500-999', '>=1000')


def physical_cores():
    try:
        text = subprocess.check_output(['lscpu', '--online', '--parse=CPU,Core,Socket'], text=True)
        allowed = os.sched_getaffinity(0) if hasattr(os, 'sched_getaffinity') else None
        rows = [line.split(',') for line in text.splitlines() if line and not line.startswith('#')]
        cores = {(socket, core) for cpu, core, socket in rows
                 if core and socket and (allowed is None or int(cpu) in allowed)}
        if cores:
            return len(cores)
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    return os.cpu_count() or 1


def suite_identity(seeds, scope):
    implementation = {name: hashlib.sha256((entry.ROOT / name).read_bytes()).hexdigest()
                      for name in entry.IMPLEMENTATION}
    seed_source = entry.SEED_PATH.read_text(encoding='utf-8')
    return dict(seeds=seeds, eval_scope=scope, implementation=digest(canonical(implementation)),
                seed_source_sha256=digest(seed_source))


def completion(root, seed, scope):
    path = root / 'external' / 'summary.json'
    if not path.is_file():
        return None
    summary = load(path)
    if summary.get('search_seed') != seed or summary.get('eval_scope') != scope:
        raise ValueError(f'run summary is bound to a different seed or evaluation scope: {root}')
    if not summary.get('valid'):
        raise ValueError(f'run ended with invalid external measurements: {root}')
    if summary.get('suite') != 'TSPLIB60' or summary.get('evaluation_seed') != entry.EXTERNAL_SEED:
        raise ValueError(f'run summary does not match fixed TSPLIB60 protocol: {root}')
    if [r['round'] for r in summary['comparison']] != list(range(entry.DEFAULT_PROFILE['rounds'] + 1)):
        raise ValueError(f'run does not contain a complete four-round search: {root}')
    return summary


def collect_result(root, seed, summary, rulers):
    champion = summary['comparison'][-1]['champion']
    champion_metrics = summary['results'][champion]
    cases = read_cases(root / 'external' / 'summary.json')
    scores = {'all': champion_metrics['mean_gap_pct']}
    scores.update((label, champion_metrics['by_city_count'][label]['mean_gap_pct']) for label in BUCKETS[1:])
    rounds = []
    for row in summary['comparison']:
        elites = [dict(source=sid, training_score_pct=row['training_scores'].get(sid),
                       external_gap_pct=summary['results'].get(sid, {}).get('mean_gap_pct'))
                  for sid in dict.fromkeys([*row['elites'], row['champion']])]
        rounds.append(dict(round=row['round'], champion=row['champion'], elites=elites))
    result = dict(seed=seed, run_dir=root.name, champion=champion, scores=scores,
                  rounds=rounds, wilcoxon=compare_rulers([cases], rulers))
    return result, cases


def print_run(result):
    print(f'搜索种子 {result["seed"]} | 交付冠军 {result["champion"][:8]}', flush=True)
    for row in result['rounds']:
        labels = []
        for elite in row['elites']:
            train, test = elite['training_score_pct'], elite['external_gap_pct']
            labels.append(f'{elite["source"][:8]} 训练={train if train is not None else "—"} '
                          f'外测={test if test is not None else "未测"}')
        print(f'R{row["round"]} 冠军 {row["champion"][:8]} | ' + ' | '.join(labels), flush=True)
    print_comparisons(result['wilcoxon'])


def write_report(path, results, cases, rulers, *, finished):
    n = len(results)
    if not n:
        return
    stats = {}
    print(f'{"全部完成" if finished else "阶段汇总"} | N={n} | TSPLIB60 冠军 Mean ± 样本Std', flush=True)
    for key in BUCKETS:
        values = [result['scores'][key] for result in results]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if n > 1 else None
        stats[key] = dict(mean_pct=mean, sample_std_pct=sd, n=n)
        print(f'{key} | {mean:.6f}% ± {f"{sd:.6f}%" if sd is not None else "未定义"}', flush=True)
    table = compare_rulers(cases, rulers)
    print('跨种子对账：先对同一实例的冠军路线长度取均值，再以60道实例做配对。', flush=True)
    print_comparisons(table)
    _atomic(path, canonical(dict(complete=finished, runs=results, champion_gap=stats,
                                 casewise_mean_wilcoxon=table)))


def run_suite(folder, seeds, workers, scope, *, dry_run=False):
    plan = suite_identity(seeds, scope)
    receipt = folder / 'suite.json'
    if folder.resolve() != folder or folder.is_relative_to(entry.OUTPUT):
        raise ValueError('suite directory must be unlinked and separate from individual FCE runs')
    print(f'FCE suite | seeds={seeds} | workers={workers} | eval_scope={scope} | {folder}', flush=True)
    if dry_run:
        if receipt.is_file() and load(receipt)['identity'] != plan:
            raise ValueError('suite seed list, scope or frozen implementation changed')
        entry.test_binding(entry.DEFAULT_PROFILE)
        return 0
    if folder.exists() and not receipt.is_file() and any(folder.iterdir()):
        raise ValueError('refusing nonempty directory without suite.json')
    folder.mkdir(parents=True, exist_ok=True)
    lease = claim_owner(folder)
    try:
        saved = load(receipt) if receipt.is_file() else dict(identity=plan, runs={})
        if saved['identity'] != plan:
            raise ValueError('suite seed list, scope or frozen implementation changed; start a new suite')
        rulers = historical_rulers()
        results, cases = [], []
        for seed in seeds:
            key = str(seed)
            if key not in saved['runs']:
                root = entry.run_path(None, seed=seed)
                saved['runs'][key] = root.name
                _atomic(receipt, canonical(saved))
            root = entry.run_path(entry.OUTPUT / saved['runs'][key])
            summary = completion(root, seed, scope)
            if summary is None:
                command = [sys.executable, '-u', str(entry.ROOT / 'runCEFFCE_TSP.py'), '--run-dir', str(root),
                           '--seed', key, '--workers', str(workers), '--eval-scope', scope]
                subprocess.run(command, cwd=entry.ROOT, check=True)
                summary = completion(root, seed, scope)
                if summary is None:
                    raise RuntimeError(f'run exited without a complete benchmark summary: {root}')
            else:
                print(f'已完成，复用结果 | seed={seed} | {root}', flush=True)
            result, detail = collect_result(root, seed, summary, rulers)
            results.append(result)
            cases.append(detail)
            print_run(result)
            write_report(folder / 'summary.json', results, cases, rulers, finished=len(results) == len(seeds))
    finally:
        lease.unlink()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', nargs='+', type=entry._search_seed, default=[2025])
    parser.add_argument('--workers', type=entry._positive_workers)
    parser.add_argument('--eval-scope', choices=entry.EVAL_SCOPES, default='elites')
    parser.add_argument('--suite-dir', type=Path, help='directory for the persistent suite and its summary')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error('each search seed must appear once')
    tag = '_'.join(f's{seed}' for seed in args.seeds)
    folder = (args.suite_dir or entry.ROOT / 'experiments' / 'cef_cloud_suite' / f'{tag}_{args.eval_scope}').absolute()
    try:
        return run_suite(folder, args.seeds, args.workers or physical_cores(), args.eval_scope, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print('Suite interrupted. Use the same command to resume.', file=sys.stderr)
        return 130
    except subprocess.CalledProcessError as error:
        print(f'FCE subprocess stopped (exit={error.returncode}). The suite checkpoint was retained.', file=sys.stderr)
        return error.returncode or 1
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'Suite stopped: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
