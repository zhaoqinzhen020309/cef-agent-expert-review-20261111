"""Offline evaluator and selector calibration for the frozen FCE solver panel."""

import argparse
from base64 import b85decode
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import platform
import random
from statistics import fmean
import time
import zlib

import numpy as np

from .cli import claim_owner
from .cloud_results import load
from .data import TSPLIB_METRIC, audit_test
from .eval_calib_fixtures import load_fixtures
from .eval_calib_selectors import bucket, evaluate_selectors
from .fce_measurements import TRACE_REQUEST, coordinate_hash
from .parallel import completed_tasks
from .patch import check_source
from .runner import Runner
from .store import canonical, digest
from .task_tools import _atomic
from .tasks import TaskAdapter


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'experiments' / 'eval_calibration'
EXTERNAL_SEED = 2025
SECONDS = 60.0
BASELINE = 'Frozen_Seed'
DIAGNOSTIC_PAIRS = (('27_R3_2d590f38', '27_R2_88d81beb'),
                    ('26_R4_synth_c454137b', '26_R2_4d37641b'))
INTEGER_SOLVERS = tuple(s for pair in DIAGNOSTIC_PAIRS for s in pair)
SCALE_LABELS = ('<200', '200-499', '500-999', '>=1000')


def coordinates(case):
    raw = zlib.decompress(b85decode(case['coordinates']))
    return np.frombuffer(raw, dtype='<f8').reshape(case['n'], 2)


def validate_fixtures(fixtures):
    sources, cases = fixtures['sources'], fixtures['cases']
    if len(sources) != 12 or BASELINE not in sources or not set(INTEGER_SOLVERS) <= sources.keys():
        raise ValueError('fixture solver panel must contain 11 solvers, all four diagnostics and Frozen_Seed')
    if Counter(x['origin'] for x in sources.values()) != {'cloud': 8, 'local': 3, 'seed': 1}:
        raise ValueError('fixture source origin counts changed')
    for label, row in sources.items():
        if not label.replace('_', '').isalnum() or digest(row['source']) != row['sha256']:
            raise ValueError(f'fixture source hash or name invalid: {label}')
        check_source(row['source'])
    if Counter(bucket(row['n']) for row in cases.values()) != {i: 12 for i in range(4)}:
        raise ValueError('D48 must contain exactly 12 cases per bucket')
    subset = fixtures['int_cases']
    if len(set(subset)) != 16 or Counter(bucket(cases[cid]['n']) for cid in subset) != {i: 4 for i in range(4)}:
        raise ValueError('D16 must contain exactly four distinct cases per bucket')
    geometries = set()
    for cid, row in cases.items():
        points = coordinates(row)
        geometry = coordinate_hash(points[np.lexsort((points[:, 1], points[:, 0]))])
        if (coordinate_hash(points) != cid or geometry != row['geometry'] or geometry in geometries
                or not np.isfinite(points).all() or np.unique(points, axis=0).shape[0] != len(points)
                or (points < 0).any() or (points > 1).any()):
            raise ValueError(f'fixture coordinates are invalid or duplicated: {cid}')
        geometries.add(geometry)
    for label, values in fixtures['cache'].items():
        if label not in sources or not values.keys() <= cases.keys() or any(
                not math.isfinite(x) or x <= 0 for x in values.values()):
            raise ValueError(f'invalid continuous cache for {label}')
    for label, row in sources.items():
        if label != BASELINE and fixtures['truth'][label]['sha256'] != row['sha256']:
            raise ValueError(f'external fixture hash changed: {label}')


def distance_matrix(points, *, integer):
    xy = points * 10_000 if integer else points
    result = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    return np.floor(result + 0.5).astype(np.int64) if integer else result


def synthetic_jobs(fixtures):
    labels, cases = fixtures['sources'], fixtures['cases']
    subset = fixtures['int_cases']
    route_required = {(label, cid) for label in INTEGER_SOLVERS for cid in subset}
    reused = {label: {cid: length for cid, length in fixtures['cache'].get(label, {}).items()
                      if (label, cid) not in route_required} for label in labels}
    continuous = [(label, cid) for cid in cases for label in labels if cid not in reused[label]]
    integer = [(label, cid) for cid in subset for label in (*INTEGER_SOLVERS, BASELINE)]
    return dict(route_required=route_required, reused=reused, continuous=continuous, integer=integer)


def measure_one(source, instance, seed, *, seconds=SECONDS, keep_route=False, trace=False):
    result = Runner(seconds).case(source, TaskAdapter('tsp'), instance, seed,
                                  research_request=TRACE_REQUEST if trace else None)
    best = result.get('progress', {}).get('best_observed')
    if (result['valid'] and best and result['objective'] > best['objective']
            and not math.isclose(result['objective'], best['objective'], rel_tol=1e-12)):
        result.update(valid=False, error='returned tour worse than verified incumbent')
    row = {key: result.get(key) for key in ('valid', 'objective', 'solver_elapsed', 'cpu_seconds', 'error', 'seed')}
    if result['valid'] and keep_route:
        row['route'] = result['solution']
    return row


def run_missing(root, stage, jobs, workers, measure, *, boot=None):
    def path(key):
        return root / stage / key[0] / (key[1] + '.json')

    found = {key: load(path(key)) for key in jobs if path(key).is_file()}
    for key, row in found.items():
        if not row.get('valid') or not math.isfinite(row['objective']) or row['objective'] <= 0:
            raise ValueError(f'invalid completed checkpoint: {stage}/{key}')
    pending = [key for key in jobs if key not in found]
    print(f'{stage} | new={len(pending)} | checkpoint={len(found)}', flush=True)
    failed = []
    for i, (key, row) in enumerate(completed_tasks(pending, measure, workers), 1):
        row = dict(row, boot_id=boot)
        if row['valid']:
            _atomic(path(key), canonical(row))
            found[key] = row
        else:
            _atomic(path(key).with_suffix('.failed.json'), canonical(row))
            failed.append((key, row['error']))
        if i % 8 == 0 or i == len(pending) or not row['valid']:
            print(f'{stage} | {i}/{len(pending)} new finished | {key[0]} {key[1][:12]}'
                  f' | valid={row["valid"]}', flush=True)
    if failed:
        raise RuntimeError(f'{stage}: {len(failed)} invalid measurements; valid checkpoints were saved; '
                           f'first failure {failed[0]}')
    return found


def test_binding(fixtures):
    path = ROOT / 'data' / 'tsplib60_original_distance_manifest.json'
    cases = {r['id']: r for r in load(path)['instances']}
    audit_test('tsp', list(cases.values()))
    if len(cases) != 60 or any(r.get('evaluation_metric') != TSPLIB_METRIC for r in cases.values()):
        raise ValueError('calibration requires original integer TSPLIB60')
    for label, row in fixtures['truth'].items():
        if set(row['cases']) != set(cases):
            raise ValueError(f'external benchmark instance IDs changed: {label}')
        for cid, observed in row['cases'].items():
            if (observed['n'] != cases[cid]['n'] or observed['reference'] != cases[cid]['reference']
                    or not isinstance(observed['objective'], int) or observed['objective'] <= 0):
                raise ValueError(f'external benchmark protocol changed: {label}/{cid}')
    return cases


def external_jobs(fixtures, cases, *, strict):
    return [(label, cid) for cid in cases for label, row in fixtures['sources'].items()
            if label != BASELINE and (strict or row['origin'] == 'local')]


def external_scores(rows):
    gaps = {key: 100 * (r['objective'] / r['reference'] - 1) for key, r in rows.items()}
    return dict(mean_gap_pct=fmean(gaps.values()), by_scale={
        label: fmean(gaps[cid] for cid, r in rows.items() if bucket(r['n']) == i)
        for i, label in enumerate(SCALE_LABELS)})


def external_stage(root, fixtures, cases, jobs, workers, boot):
    sources = fixtures['sources']
    adapter = TaskAdapter('tsp')

    def run_case(key):
        label, cid = key
        return measure_one(sources[label]['source'], adapter.load(cases[cid]), EXTERNAL_SEED)

    result = run_missing(root, 'external', jobs, workers, run_case, boot=boot)
    tested = {label for label, _ in jobs}
    gold, calibration = {}, {}
    for label, row in fixtures['truth'].items():
        if label not in sources:
            continue
        if label in tested:
            samples = {cid: dict(n=r['n'], reference=r['reference'], objective=int(result[label, cid]['objective']))
                       for cid, r in cases.items()}
            if any(result[label, cid]['objective'] != samples[cid]['objective'] for cid in samples):
                raise RuntimeError(f'noninteger TSPLIB result: {label}')
            report = dict(cases=samples, provenance='new_cloud_measurements', workers=workers,
                          boot_ids=sorted({result[label, cid]['boot_id'] or 'unavailable' for cid in samples}))
        else:
            samples = row['cases']
            report = dict(cases=samples, provenance='archived_cloud_measurements', workers=row['workers'],
                          run=row['run'])
        gold[label] = dict(report, source_sha256=row['sha256'], **external_scores(samples))
        if row['origin'] == 'local':
            before, after = external_scores(row['cases']), external_scores(samples)
            calibration[label] = dict(
                local=before, cloud=after, cloud_minus_local_pp=after['mean_gap_pct']-before['mean_gap_pct'],
                cloud_minus_local_by_scale_pp={k: after['by_scale'][k]-before['by_scale'][k] for k in SCALE_LABELS},
                paired=pair_stats([samples[cid]['objective'] for cid in cases],
                                  [row['cases'][cid]['objective'] for cid in cases]))
    _atomic(root / 'external_summary.json', canonical(dict(gold=gold, cloud_vs_desktop=calibration)))
    return gold, calibration


def pair_stats(left, right):
    vals = [100 * (x / y - 1) if not math.isclose(x, y, rel_tol=1e-12) else 0.
            for x, y in zip(left, right, strict=True)]
    return dict(record=[sum(v < 0 for v in vals), sum(v > 0 for v in vals), vals.count(0.)],
                mean_relative_pct=fmean(vals))


def synthetic_stage(root, fixtures, plan, workers, boot):
    sources, cases = fixtures['sources'], fixtures['cases']

    def measure(key, *, integer):
        label, cid = key
        meta = cases[cid]
        matrix = distance_matrix(coordinates(meta), integer=integer)
        return measure_one(sources[label]['source'], dict(distance_matrix=matrix.tolist(), reference=1),
                           meta['seed'], keep_route=(label, cid) in plan['route_required'], trace=True)

    continuous = run_missing(root, 'continuous', plan['continuous'], workers,
                             lambda key: measure(key, integer=False), boot=boot)
    integer = run_missing(root, 'integer', plan['integer'], workers,
                          lambda key: measure(key, integer=True), boot=boot)
    combined = {label: dict(vals) for label, vals in plan['reused'].items()}
    integer_lengths = {label: {} for label in (*INTEGER_SOLVERS, BASELINE)}
    for (label, cid), value in continuous.items():
        combined[label][cid] = value['objective']
    for (label, cid), value in integer.items():
        integer_lengths[label][cid] = value['objective']
    rescored = {label: {} for label in INTEGER_SOLVERS}
    adapter = TaskAdapter('tsp')
    for cid in fixtures['int_cases']:
        matrix = distance_matrix(coordinates(cases[cid]), integer=True).tolist()
        for label in INTEGER_SOLVERS:
            rescored[label][cid] = adapter.objective(dict(distance_matrix=matrix), continuous[label, cid]['route'])
    return combined, integer_lengths, rescored


def window_batches(cities, history, *, draws=24):
    """Stratified sampling without replacement, using archived final-board proportions."""
    rng = random.Random(2025)
    grouped = [[cid for cid in sorted(cities) if bucket(cities[cid]) == i] for i in range(4)]
    for seed, record in sorted(history.items()):
        mix = Counter(bucket(record['cities'][cid]) for cid in record['boards'][-1])
        ideal = [mix[i] * 12 / 64 for i in range(4)]
        quotas = [int(x) for x in ideal]
        for i in sorted(range(4), key=lambda i: (quotas[i] - ideal[i], i))[:12 - sum(quotas)]:
            quotas[i] += 1
        for i in range(draws):
            yield seed, i, quotas, [cid for group, num in zip(grouped, quotas)
                                    for cid in rng.sample(group, num)]


def ranking_summary(rules):
    fields = ('ranking', 'selected', 'spearman', 'kendall_tau', 'pairwise_inversion_pct', 'top1_regret_pp')
    return {name: {key: row[key] for key in fields} for name, row in rules.items()}


def selector_stage(fixtures, gold, continuous, integer, rescored):
    truth = {label: row['mean_gap_pct'] for label, row in gold.items()}
    cities = {cid: r['n'] for cid, r in fixtures['cases'].items()}
    history = {}
    for seed, run in fixtures['historical'].items():
        labels = run['sources']
        lengths = {label: run['lengths'][label] for label in labels}
        baseline = run['lengths'][BASELINE]
        history_truth = {label: external_scores(fixtures['truth'][label]['cases'])['mean_gap_pct'] for label in labels}
        union = list(dict.fromkeys(cid for board in run['boards'] for cid in board))
        common = [cid for cid in union if cid in baseline and all(cid in row for row in lengths.values())]
        history[seed] = dict(run=run['run'], union_count=len(union), common_count=len(common),
                             coverage={label: sum(cid in row for cid in union) for label, row in lengths.items()},
                             truth=history_truth, rules=evaluate_selectors(lengths, baseline, run['cities'], common,
                                                                           run['boards'][-1], history_truth))
    baseline = continuous[BASELINE]
    candidates = {k: v for k, v in continuous.items() if k != BASELINE}
    batches = list(window_batches(cities, fixtures['historical']))
    panel = evaluate_selectors(candidates, baseline, cities, list(cities), batches[0][3], truth)
    simulations = []
    for seed, draw, quotas, window in batches:
        simulation = evaluate_selectors(candidates, baseline, cities, window, window, truth)
        simulations.append(dict(seed_shape=seed, draw=draw, quotas=quotas, cases=window,
                                rules=ranking_summary(simulation)))
    metrics = ('spearman', 'kendall_tau', 'pairwise_inversion_pct', 'top1_regret_pp')
    simulations_mean = {rule: {
        metric: fmean(values) if (values := [e['rules'][rule][metric] for e in simulations
                                            if e['rules'][rule][metric] is not None]) else None
        for metric in metrics} for rule in panel}
    ids = fixtures['int_cases']
    diagnostic = {}
    for lhs, rhs in DIAGNOSTIC_PAIRS:
        continuous_left = [continuous[lhs][c] for c in ids]
        continuous_right = [continuous[rhs][c] for c in ids]
        rescored_left = [rescored[lhs][c] for c in ids]
        rescored_right = [rescored[rhs][c] for c in ids]
        diagnostic[f'{lhs} vs {rhs}'] = dict(
            continuous=pair_stats(continuous_left, continuous_right),
            same_tours_integer_rescored=pair_stats(rescored_left, rescored_right),
            reoptimized_integer=pair_stats([integer[lhs][c] for c in ids], [integer[rhs][c] for c in ids]),
            distinct_to_integer_tie_cases=[c for i, c in enumerate(ids)
                                           if not math.isclose(continuous_left[i], continuous_right[i], rel_tol=1e-12)
                                           and rescored_left[i] == rescored_right[i]])
    int_truth = {label: truth[label] for label in INTEGER_SOLVERS}
    shortlist = [c for c in ids if bucket(cities[c]) >= 2]
    int_rules = evaluate_selectors({label: integer[label] for label in INTEGER_SOLVERS},
                                   integer[BASELINE], cities, ids, shortlist, int_truth)
    float_rules = evaluate_selectors({label: continuous[label] for label in INTEGER_SOLVERS},
                                     baseline, cities, ids, shortlist, int_truth)
    return dict(historical=history, dense_48=panel, slide_window_case_ids=batches[0][3],
                dense_biased_simulations=simulations, biased_window_average=simulations_mean,
                integer_diagnostics=dict(pairs=diagnostic, continuous_rules=float_rules, integer_rules=int_rules,
                                         same_tours_integer_lengths=rescored))


def host_details():
    proc = Path('/proc/cpuinfo')
    descriptions = {}
    if proc.is_file():
        for line in proc.read_text(encoding='utf-8').splitlines():
            name, _, value = line.partition(':')
            if name.strip() in ('vendor_id', 'model name', 'cpu family', 'model', 'stepping'):
                descriptions.setdefault(name.strip(), value.strip())
    boot = Path('/proc/sys/kernel/random/boot_id')
    return dict(system=platform.system(), machine=platform.machine(), processor=platform.processor(),
                cpu=descriptions, logical_cpus=os.cpu_count(),
                affinity=len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                boot=boot.read_text(encoding='ascii').strip() if boot.is_file() else None)


def freeze(path, identity, *, dry_run):
    if path.is_file():
        if load(path) != identity:
            raise ValueError('calibration identity changed; use an empty output subdirectory')
    elif not dry_run:
        _atomic(path, canonical(identity))


def print_summary(report):
    print('TSPLIB60 official integer distance | ascending gap', flush=True)
    for label, result in sorted(report['gold_truth'].items(), key=lambda x: x[1]['mean_gap_pct']):
        print(f'{label} | {result["mean_gap_pct"]:.6f}% | {result["provenance"]}', flush=True)
    for name, rules in [('D48', report['selection']['dense_48']), *[
            (seed, data['rules']) for seed, data in report['selection']['historical'].items()]]:
        for rule, row in rules.items():
            print(f'{name} | {rule} | {row["selected"]} | rho={row["spearman"]}'
                  f' | tau={row["kendall_tau"]} | inversions={row["pairwise_inversion_pct"]}'
                  f' | regret={row["top1_regret_pp"]:.6f} pp', flush=True)
    for label, row in report['cloud_vs_desktop'].items():
        print(f'Cloud minus desktop | {label} | {row["cloud_minus_local_pp"]:+.6f} pp', flush=True)
    for pair, row in report['selection']['integer_diagnostics']['pairs'].items():
        keys = ('continuous', 'same_tours_integer_rescored', 'reoptimized_integer')
        print(f'D16 {pair} | wins/losses/ties: ' + ' | '.join(str(row[k]['record']) for k in keys), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--remeasure-cloud-truth', action='store_true',
                        help='measure all 11 TSPLIB solvers on this boot instead of reusing eight archived results')
    parser.add_argument('--dry-run', action='store_true', help='validate inputs and count jobs without solving or writing')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('workers must be a positive integer')
    if args.workers != 16 and not args.remeasure_cloud_truth:
        parser.error('archived external results require 16 workers; use --remeasure-cloud-truth for other settings')
    root = args.output_dir.absolute()
    if OUTPUT.resolve() != OUTPUT or root.resolve() != root or not root.is_relative_to(OUTPUT):
        parser.error(f'output must be an unlinked path under {OUTPUT}')
    if root != OUTPUT and len(root.relative_to(OUTPUT).parts) != 1:
        parser.error('output can be the calibration directory or one direct child')
    try:
        start = time.time()
        fixtures = load_fixtures()
        validate_fixtures(fixtures)
        cases = test_binding(fixtures)
        external = external_jobs(fixtures, cases, strict=args.remeasure_cloud_truth)
        plan = synthetic_jobs(fixtures)
        host = host_details()
        files = ('run_eval_calibration.py', 'eval_calib_selectors.py', 'fce_rules.py', 'stable_selection.py',
                 'runner.py', 'worker.py', 'tasks.py', 'patch.py', 'fce_measurements.py', 'data.py',
                 'cloud_tsplib.py')
        implementation = {name: hashlib.sha256((ROOT / 'cef' / name).read_bytes()).hexdigest()
                          for name in files if (ROOT / 'cef' / name).is_file()}
        if args.remeasure_cloud_truth and host['system'] == 'Linux' and not host['boot']:
            raise ValueError('strict cloud mode requires the Linux boot identity')
        identity = dict(version=1, fixtures_sha256=digest(canonical(fixtures)),
                        external_manifest_sha256=digest(canonical(cases)), workers=args.workers,
                        seconds=SECONDS, external_seed=EXTERNAL_SEED, implementation=implementation,
                        strict=args.remeasure_cloud_truth,
                        machine={k: v for k, v in host.items() if k != 'boot'},
                        boot=host['boot'] if args.remeasure_cloud_truth else None)
        print(f'Calibration | output={root} | workers={args.workers} | 60s/case', flush=True)
        print(f'A TSPLIB60 {len(external)} new jobs; B D48 {len(plan["continuous"])} new jobs, '
              f'{sum(map(len, plan["reused"].values()))} historical hits; '
              f'D16 integer {len(plan["integer"])} new jobs', flush=True)
        waves = sum(math.ceil(n / args.workers) for n in (len(external), len(plan['continuous']), len(plan['integer'])))
        print(f'Nominal cold-start upper estimate at full solver budgets: {waves} minutes plus overhead.', flush=True)
        freeze(root / 'freeze.json', identity, dry_run=True)
        if args.dry_run:
            return 0
        root.mkdir(parents=True, exist_ok=True)
        if not (root / 'freeze.json').is_file() and any(root.iterdir()):
            if any(not p.is_dir() or p.is_symlink() or not (p / 'freeze.json').is_file() for p in root.iterdir()):
                raise ValueError('refusing a nonempty output without calibration identity')
        if any(p.is_symlink() or p.is_dir() and p.resolve() != p for p in root.rglob('*')):
            raise ValueError('linked file or directory in calibration output')
        owner = claim_owner(root)
        try:
            freeze(root / 'freeze.json', identity, dry_run=False)
            gold, cpu = external_stage(root, fixtures, cases, external, args.workers, host['boot'])
            continuous, integer, rescored = synthetic_stage(root, fixtures, plan, args.workers, host['boot'])
            selected = selector_stage(fixtures, gold, continuous, integer, rescored)
            report = dict(protocol=identity, host=host, gold_truth=gold, cloud_vs_desktop=cpu,
                          measurement_note=('Archived cells come from the prior cloud instance records. '
                                            'Differences between desktop and cloud measure the complete platforms.'),
                          history_truth_note='Historical boards always use the four archived cloud results per seed.',
                          synthetic=dict(cases={cid: {k: v for k, v in r.items() if k != 'coordinates'}
                                                for cid, r in fixtures['cases'].items()},
                                         integer_cases=fixtures['int_cases'], continuous=continuous, integer=integer,
                                         reused_continuous={label: sorted(rows) for label, rows in plan['reused'].items()}),
                          selection=selected, elapsed_current_invocation_seconds=time.time()-start)
            path = root / 'calibration_report.json'
            _atomic(path, canonical(report))
            print_summary(report)
            print(path, flush=True)
        finally:
            owner.unlink()
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'Calibration stopped: {error}\n')
    except KeyboardInterrupt:
        print('Calibration paused; rerun with the same options to resume.', flush=True)
        return 130
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
