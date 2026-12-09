"""Independent one-round controls and causal witness treatment."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
import sys

from . import run_ab_single_round as ab
from .fce_counterexample_witness import VARIANTS, lineage_codes, prepare_witnesses
from .stable_selection import ObjectiveAdapter
from .tasks import TaskAdapter


STAGES = ('step2a_rescue', 'step2b_baseline', 'step3_witness')
SCALES = ('All-60', '<200', '200-499', '500-999', '>=1000')
SEEDS = (2025, 2026, 2027)


@dataclass
class Job:
    seed: int
    path: Path
    inputs: object
    race: object
    ruler: dict


def staged_inputs(stage, seed, fixtures, sealed, provenance):
    exp = 'rescue_seed' if stage == STAGES[0] else 'break_26r2'
    # The frozen seed normalizes both arms without using later or unrelated solvers' scores.
    return ab.setup_inputs(exp, seed, fixtures, sealed, provenance, causal=True)


def make_jobs(stage, seeds, out, fixtures, sealed, origin, test):
    if ab.digest((ab.ROOT / 'cef' / 'seeds' / 'tsp.py').read_text(encoding='utf-8')) != fixtures['sources'][ab.BASE]['sha256']:
        raise ValueError('workspace frozen seed differs from the trial binding')
    for seed in seeds:
        inputs = staged_inputs(stage, seed, fixtures, sealed, origin)
        for cid, row in inputs.cases.items():
            if (ab.coordinate_hash(ab.coordinates(row)) != cid or any(
                    value['seed'] != row['seed'] or not value['valid']
                    for key, value in inputs.cached.items() if key[1] == cid)):
                raise ValueError(f'training coordinate or cached evaluation seed mismatch: {cid}')
        race = ab.RaceBoard({c: inputs.cases[c]['n'] for c in inputs.board}, inputs.for_scoring, seed)
        path = out / stage / f's{seed}'
        if path.resolve() != path:
            raise ValueError('staged output must not follow a symbolic link')
        ruler = fixtures['truth'][inputs.external_ruler]
        if (set(ruler['cases']) != {row['id'] for row in test['instances']} or
                any(ruler['cases'][row['id']]['reference'] != row['reference'] or
                    ruler['cases'][row['id']]['n'] != row['n'] for row in test['instances'])):
            raise ValueError('external ruler does not match original TSPLIB60')
        yield Job(seed, path, inputs, race, ruler)


def paired_gaps(external, clean):
    def measure(row, scale):
        if not row or not row['solver']['valid']:
            return None
        if scale == 'All-60':
            return row['solver']['mean_gap_pct']
        return row['solver']['by_city_count'][scale]['mean_gap_pct']

    result = []
    for scale in SCALES:
        ours = measure(external, scale)
        other = measure(clean, scale)
        parent = external['historical']['mean_gap_pct'] if scale == 'All-60' else external['historical']['by_scale'][scale]
        result.append(dict(scale=scale, witness_gap_pct=ours, clean_gap_pct=other, parent_gap_pct=parent,
                           delta_clean_pp=ours - other if ours is not None and other is not None else None,
                           delta_parent_pp=ours - parent if ours is not None else None))
    return result


def after_external(out, job, report):
    base = out / 'step2b_baseline' / f's{job.seed}'
    clean = None
    state = 'missing'
    if (base / 'summary.json').is_file():
        control = ab.read_json(base / 'manifest.json')
        treatment = ab.read_json(job.path / 'manifest.json')
        contract = ('parent', 'board', 'solve_seeds', 'seconds', 'workers', 'external_sha256',
                    'ruler_sha256', 'regret_reference_sha256', 'search_seed', 'code_hashes')
        if control['mode'] == 'clean_baseline' and all(control[k] == treatment[k] for k in contract):
            clean = ab.read_json(base / 'summary.json')['external']
            state = 'matched' if clean['solver']['valid'] else 'invalid'
        else:
            state = 'different_contract'
    result = dict(seed=job.seed, control=state, rows=paired_gaps(report['external'], clean))
    ab._atomic(job.path / 'comparison.json', ab.canonical(result))
    return result


def show_table(label, rows):
    print(f'{label} | scale | witness% | control% | archived parent% | Δcontrol pp | Δparent pp', flush=True)
    for row in rows:
        values = ['--' if v is None else f'{v:+.6f}' for k, v in row.items() if k != 'scale']
        print(f'{row["scale"]} | ' + ' | '.join(values), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=STAGES)
    parser.add_argument('--seeds')
    parser.add_argument('--out-dir', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--calibration-dir', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    a = parser.parse_args(argv)
    try:
        rescue = a.stage == STAGES[0]
        treatment = a.stage == STAGES[2]
        mode = 'witness_ours' if treatment else 'clean_baseline'
        seeds = [int(x) for x in (a.seeds or ('2025' if rescue else '2025,2026,2027')).split(',')]
        if (len(set(seeds)) != len(seeds) or any(s not in SEEDS for s in seeds)
                or rescue and seeds != [2025] or a.workers < (4 if treatment else 1)):
            raise ValueError('require the specified fixed seeds and at least four workers for the evidence stage')
        out = a.out_dir.absolute()
        evidence_root = out / 'step3_witness' / 'causal_evidence'
        if evidence_root.resolve() != evidence_root:
            raise ValueError('evidence cache must not follow a symbolic link')
        fixtures = ab.load_fixtures()
        ab.validate_fixtures(fixtures)
        sealed = ab.load_ab_fixtures()
        if ab.digest(ab.canonical(sealed)) != ab.PAYLOAD_SHA256:
            raise ValueError('sealed trial fixture changed')
        default = ab.ROOT / 'experiments' / 'eval_calibration'
        cache = a.calibration_dir or (default if (default / 'calibration_report.json').exists() else None)
        origin = None if rescue else ab.validated_panel(cache, fixtures, sealed['calibration'])
        test = ab.test_binding(ab.DEFAULT_PROFILE)
        jobs = list(make_jobs(a.stage, seeds, out, fixtures, sealed, origin, test))
        for job in jobs:
            print(f'{a.stage} | {mode} | seed={job.seed} | parent={job.inputs.parent[:8]} | board={len(job.inputs.board)}'
                  f' | R_bal normalized by frozen seed | external=60 | workers={a.workers} | {job.path}', flush=True)
        if treatment:
            codes = lineage_codes(fixtures, jobs[0].inputs.parent)
            cases = jobs[0].inputs.cases
            count = sum(row['n'] >= 317 for row in cases.values())
            print(f'Causal evidence | cases={count} | solves={count * len(VARIANTS)} | '
                  f'lineage 2026 through R2 | one shared cache | {evidence_root}', flush=True)
        if a.dry_run:
            return 0
        env = ab.ROOT / '.env'
        ab.load_env(env if env.is_file() else None)
        witnesses = None
        if treatment:
            with ab.owned(evidence_root):
                witnesses = prepare_witnesses(evidence_root, cases, codes, ObjectiveAdapter(TaskAdapter('tsp')), a.workers)
        valid = True
        comparisons = []
        for job in jobs:
            report = ab.run_seed(job.path, mode, a.stage, job.seed, a.workers, job.inputs, job.race,
                                 test, job.ruler, witnesses=witnesses)
            external = report['external']
            valid &= external['solver']['valid']
            print(f'Seed {job.seed} | delivery={report["delivery"]["source_id"][:8]} | '
                  f'TSPLIB60 Gap%={external["solver"]["mean_gap_pct"]}', flush=True)
            if treatment:
                comparison = after_external(out, job, report)
                comparisons.append(comparison)
                show_table(f'Seed {job.seed} control={comparison["control"]}', comparison['rows'])
        if treatment:
            matched = [r for r in comparisons if r['control'] == 'matched' and r['rows'][0]['witness_gap_pct'] is not None]
            aggregate = [dict(scale=scale, **{k: fmean(r['rows'][i][k] for r in matched)
                         for k in matched[0]['rows'][i] if k != 'scale'}) for i, scale in enumerate(SCALES)] if matched else []
            ab._atomic(out / a.stage / 'comparison.json', ab.canonical(dict(seeds=comparisons, paired_count=len(matched),
                       mean=aggregate)))
            if aggregate:
                show_table(f'Paired means N={len(matched)}', aggregate)
        return 0 if valid else 1
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f'Staged validation halted: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
