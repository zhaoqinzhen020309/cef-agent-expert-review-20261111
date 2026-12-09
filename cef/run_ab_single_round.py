"""One frozen-board FCE thesis per seed, followed by a blind external benchmark."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

from runCEFFCE_TSP import IMPLEMENTATION, test_binding
from runCEFOvernightV1 import benchmark_metrics

from .ab_single_round_fixtures import PAYLOAD_SHA256, load_ab_fixtures
from .cli import claim_owner, load_env
from .eval_calib_fixtures import load_fixtures
from .fce import BASE_PROMPT, DEFAULT_PROFILE, FCE, OBSERVER_PROMPT
from .fce_measurements import TRACE_REQUEST, TrainingLedger, coordinate_hash
from .fce_whitebox_race import REQUEST_LIMIT, RaceBoard
from .fce_whitebox_tools import DIAGNOSTIC_POLICY, WITNESS_POLICY, WhiteboxTools, race_schemas
from .parallel import completed_tasks
from .round_benchmark import evaluate_snapshot
from .runner import Runner
from .run_eval_calibration import coordinates, external_scores, validate_fixtures
from .store import Archive, canonical, digest
from .task_tools import _atomic
from .tool_session import RoundRequestBudget, TaskBlocked, ToolSession, ToolSessionError


ROOT = Path(__file__).resolve().parents[1]
PARENT = '26_R2_4d37641b'
REFERENCE = '27_R4_7c9b0174'
BASE = 'Frozen_Seed'
VERSION = 1
RACE_PROMPT = ('Use the opening diagnosis and complete source to formulate a falsifiable local change. '
               'Patch an exact code anchor or register a complete module. Inspect only authorized inputs. '
               'Use evaluate_candidate for formal selection, then improve a vaulted draft using the measured '
               'weakest cases and per-layer comparisons. The host decides from the complete-board mean log ratio. '
               'Call finalize_round when done. ' + DIAGNOSTIC_POLICY)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def validated_panel(directory, fixtures, sealed):
    protocol = sealed['protocol']
    if (protocol['seconds'] != 60 or protocol['external_seed'] != 2025
            or protocol['fixtures_sha256'] != digest(canonical(fixtures))):
        raise ValueError('frozen calibration contract changed')
    if directory is None:
        return 'sealed_verified_cloud_calibration'
    report = read_json(directory / 'calibration_report.json')
    if report['protocol'] != protocol or read_json(directory / 'freeze.json') != protocol:
        raise ValueError('cloud calibration identity mismatch')
    synthetic = report['synthetic']
    for cid, case in fixtures['cases'].items():
        if synthetic['cases'][cid] != {k: v for k, v in case.items() if k != 'coordinates'}:
            raise ValueError(f'case or solve seed mismatch in cloud cache: {cid}')
    for label, receipt in sealed['measurements'].items():
        if (receipt['source_id'] != fixtures['sources'][label]['sha256']
                or synthetic['continuous'][label] != receipt['values']):
            raise ValueError(f'cloud case objective/source mismatch: {label}')
        reused = set(synthetic['reused_continuous'][label])
        for cid, value in receipt['values'].items():
            if cid in reused:
                verified = fixtures['cache'][label][cid] == value
            else:
                row = read_json(directory / 'continuous' / label / (cid + '.json'))
                verified = row['valid'] and row['objective'] == value and row['seed'] == fixtures['cases'][cid]['seed']
            if not verified:
                raise ValueError(f'unverified cloud calibration receipt: {label}/{cid}')
    return 'live_verified_cloud_calibration'


def setup_inputs(exp, search_seed, fixtures, sealed, provenance, *, causal=False):
    base = fixtures['sources'][BASE]
    sources = {base['sha256']: base['source']}
    if exp == 'break_26r2':
        cal = sealed['calibration']
        parent = fixtures['sources'][PARENT]['sha256']
        reference = None if causal else fixtures['sources'][REFERENCE]['sha256']
        labels = (PARENT,) if causal else (PARENT, REFERENCE)
        sources.update({fixtures['sources'][label]['sha256']: fixtures['sources'][label]['source']
                        for label in labels})
        cases = fixtures['cases']
        cached = {}
        for label, row in cal['measurements'].items():
            sid = fixtures['sources'][label]['sha256']
            if row['source_id'] != sid or row['values'].keys() != cases.keys():
                raise ValueError('sealed cache source/dataset mismatch')
            cached.update({(sid, c): dict(valid=True, objective=v, seed=cases[c]['seed'], error=None,
                                          self_regret=None, cache_origin=provenance)
                           for c, v in row['values'].items()})
        scores = ({c: cached[base['sha256'], c]['objective'] for c in cases} if causal else cal['pool_reference'])
        return SimpleNamespace(cases=cases, board=list(cases), parent=parent, reference=reference, sources=sources,
                               for_scoring=scores, cached=cached, external_ruler=PARENT,
                               board_origin='D48', provenance=provenance)
    cold = sealed['cold'].get(str(search_seed))
    if cold is None:
        raise ValueError('rescue_seed has original B0 boards only for 2025, 2026 and 2027')
    parent = base['sha256']
    cached = {(parent, c): r for c, r in cold['parent_scores'].items()}
    ruler = next(k for k in fixtures['truth'] if k.startswith(f'{search_seed % 100}_R1_'))
    return SimpleNamespace(cases=cold['cases'], board=cold['board'], parent=parent, reference=None, sources=sources,
                           for_scoring={c: r['objective'] for (_, c), r in cached.items()}, cached=cached,
                           external_ruler=ruler, board_origin=cold['run'], provenance='sealed_cloud_cold_board')


def trial_profile(profile, cases):
    seeds = {cid: row['seed'] for cid, row in cases.items()}
    unique = set(seeds.values())
    return dict(profile, solver_seed=next(iter(unique)) if len(unique) == 1 else seeds)


class TrialLedger(TrainingLedger):
    def __init__(self, engine, inputs):
        super().__init__(engine.root, trial_profile(engine.profile, inputs.cases),
                         engine.materials, engine.archive)
        self.case_seeds = {cid: self.case_seed(cid) for cid in inputs.cases}
        cache = getattr(inputs, 'cache_archive', None)
        if cache is not None:
            self.import_cache(cache, sources={engine.seed}, cases=set(inputs.cases))
        self.paired_relabels = {(r['source'], r['case']): r for r in self.archive.of('trial_relabel')}
        self.relabel_runner = Runner(10)

    def same_budget_relabels(self, sid, cases):
        pending = [cid for cid in cases if (sid, cid) not in self.paired_relabels]
        if pending:
            source = self.sources.read_source(sid)
            relabeled = {cid: self.materials.relabel(cid) for cid in pending}

            def solve(key):
                original, measured = key
                row = self.relabel_runner.case(source, self.adapter, self.materials.instance(measured),
                                               self.case_seeds[original], research_request=TRACE_REQUEST)
                progress = row.get('progress') or {}
                best = progress.get('best_observed')
                error = row.get('error')
                if row['valid']:
                    if not best:
                        error = 'no verified observer solution'
                    elif row['objective'] > best['objective'] and not math.isclose(
                            row['objective'], best['objective'], rel_tol=1e-12):
                        error = 'returned solution worse than verified incumbent'
                return dict(case=measured, objective=row.get('objective'), error=error, valid=row['valid'] and not error,
                            best_observed_objective=best['objective'] if best else None,
                            error_location=row.get('error_location', []))

            partial = {cid: {} for cid in pending}
            jobs = [(cid, measured) for cid in pending for measured in dict.fromkeys((cid, relabeled[cid]))]
            for (cid, measured), row in completed_tasks(jobs, solve, self.profile['workers']):
                partial[cid][measured] = row
                other = relabeled[cid]
                if cid in partial[cid] and other in partial[cid]:
                    receipt = dict(source=sid, case=cid, size=self.materials.cases[cid]['n'],
                                   seconds=self.relabel_runner.limit, seed=self.case_seeds[cid],
                                   original=partial[cid][cid], relabeled=partial[cid][other],
                                   is_distinct_relabel=cid != other)
                    self.archive.add('trial_relabel', receipt)
                    self.paired_relabels[sid, cid] = receipt
        return [self.paired_relabels[sid, cid] for cid in cases]


def run_thesis(engine, mode, inputs, race, search_seed, *, witnesses=None):
    engine.round = 1
    if mode == 'legacy':
        complement = dict(source_id=inputs.reference, source=inputs.sources[inputs.reference]) if inputs.reference else None
        outcome, _ = engine._stage('thesis', dict(parent_source=inputs.sources[inputs.parent],
            complement=complement, board=engine._feedback(inputs.board, inputs.parent, []),
            search_seed=search_seed), board=inputs.board, parent=inputs.parent,
            elites=[c for c in (inputs.parent, inputs.reference) if c])
        delivery = outcome.get('delivery') or {}
        sid = delivery.get('source_id') if delivery.get('status') == 'accepted_board' else inputs.parent
        return dict(source_id=sid, parent=inputs.parent, legacy=outcome)
    treatment = mode == 'witness_ours'
    if (treatment and not witnesses) or (not treatment and witnesses is not None):
        raise ValueError('witness capability is restricted to the treatment with measured solution pairs')
    root = engine.root / 'rounds' / '01' / 'thesis'
    tools = WhiteboxTools(engine, Archive(root / 'research'), race, inputs.parent, inputs.reference,
                          witnesses=witnesses, opening_relabels=mode == 'whitebox_race')
    context = dict(search_seed=search_seed, solver_seconds=60, contract=engine.materials.contract,
                   state=tools.opening())
    budget = RoundRequestBudget(Archive(root / 'budget'), 2, 'algorithm', REQUEST_LIMIT)
    system = ' '.join((BASE_PROMPT, OBSERVER_PROMPT, RACE_PROMPT))
    if treatment:
        system += ' ' + WITNESS_POLICY
    session = ToolSession(root, engine._model('thesis', Archive(root / 'provider')), race_schemas(witnesses=treatment),
                          tools.call, role='thesis', system=system,
                          payload=context, max_turns=REQUEST_LIMIT, runtime_v2=True, round_budget=budget,
                          completion_tools=['finalize_round', 'evaluate_candidate'], compact_journal=True,
                          replay_pure_tools=True, dispatch_call_id=True, retry_truncated=True)
    try:
        return session.run()
    except TaskBlocked as error:
        blocked = session.archive.of('blocked')
        if not blocked or blocked[-1].get('cause') != 'round_request_limit':
            raise RuntimeError(f'Thesis blocked: {error}') from error
        return dict(tools.finalize_round()['task_completion']['value'], end_reason=str(error))
    except ToolSessionError as error:
        if str(error) != 'task turn limit reached without accepted submission':
            raise
        return dict(tools.finalize_round()['task_completion']['value'], end_reason=str(error))


def score_external(root, source, test, ruler, workers):
    result = evaluate_snapshot(source, dict(solver_time_limit_s=60, evaluation_workers=workers), test,
                               root / 'external' / 'by_source' / digest(source), retry_interrupted=True)
    metrics = benchmark_metrics(result, test)
    baseline = external_scores(ruler['cases'])
    mean = metrics['mean_gap_pct']
    return dict(solver=metrics, historical=baseline, historical_source=ruler['sha256'],
                delta_pp=mean - baseline['mean_gap_pct'] if mean is not None else None,
                delta_by_scale_pp={layer: (m['mean_gap_pct'] - baseline['by_scale'][layer]
                                          if m['mean_gap_pct'] is not None else None)
                                   for layer, m in metrics['by_city_count'].items()},
                evaluation_seed=2025, seconds_per_case=60)


@contextmanager
def owned(root):
    root.mkdir(parents=True, exist_ok=True)
    lock = claim_owner(root)
    try:
        yield
    finally:
        lock.unlink()


def run_seed(root, mode, exp, search_seed, workers, inputs, race, test, ruler, *, witnesses=None):
    files = {ROOT / name for name in IMPLEMENTATION}
    files.update((Path(__file__).resolve(), *Path(__file__).parent.glob('fce_whitebox_*.py')))
    staged = mode in ('clean_baseline', 'witness_ours')
    if staged:
        files.update(Path(__file__).with_name(name) for name in
                     ('run_staged_validation.py', 'fce_counterexample_witness.py'))
    hashes = {p.relative_to(ROOT).as_posix(): digest(p.read_text(encoding='utf-8')) for p in files}
    identity = dict(version=VERSION, experiment=exp, mode=mode, search_seed=search_seed, workers=workers,
                    parent=inputs.parent, reference=inputs.reference, board=inputs.board,
                    input_sha256=PAYLOAD_SHA256, code_hashes=hashes, fixture_origin=inputs.board_origin,
                    solve_seeds={c: inputs.cases[c]['seed'] for c in inputs.board},
                    seconds=60, external_sha256=digest(canonical(test)), ruler_sha256=digest(canonical(ruler)))
    if staged:
        identity.update(regret_reference_sha256=digest(canonical(race.references)),
                        witnesses_sha256=digest(canonical(witnesses)) if witnesses is not None else None)
    with owned(root):
        manifest, delivery, report = (root / name for name in ('manifest.json', 'delivery.json', 'summary.json'))
        if manifest.exists() and read_json(manifest) != identity:
            raise ValueError('single-round trial differs from frozen resume identity; use a new output directory')
        if not manifest.exists():
            if any(p.name != 'owner.lock' for p in root.iterdir()):
                raise ValueError('refusing to adopt an output without a matching trial manifest')
            _atomic(manifest, canonical(identity))
        if report.exists():
            return read_json(report)
        if delivery.exists():
            locked = read_json(delivery)
            source_archive = Archive(root / 'training', read_only=True)
        else:
            profile = dict(DEFAULT_PROFILE, seed=search_seed, workers=workers, capacity=len(inputs.board))
            seed = load_fixtures()['sources'][BASE]['source']
            engine = FCE(root, trial_profile(profile, inputs.cases), seed)
            for sid, source in inputs.sources.items():
                if engine.archive.source(source) != sid:
                    raise ValueError('frozen source hash changed')
            for cid in inputs.board:
                row = inputs.cases[cid]
                metadata = {k: v for k, v in row.items() if k != 'coordinates'}
                metadata.update(id=cid, hypothesis=row.get('hypothesis') or row['label'])
                engine.materials._store(coordinates(row), metadata)
            engine.ledger = TrialLedger(engine, inputs)
            engine.ledger.evaluate(list(inputs.sources), inputs.board)
            baseline = engine.ledger.objectives(engine.seed, inputs.board)
            race = RaceBoard(race.sizes, dict(zip(inputs.board, baseline, strict=True)), search_seed)
            if mode == 'witness_ours':
                locked = run_thesis(engine, mode, inputs, race, search_seed, witnesses=witnesses)
            else:
                locked = run_thesis(engine, mode, inputs, race, search_seed)
            if staged:
                locked['breakthrough'] = locked['source_id'] != inputs.parent
            source_archive = engine.archive
            _atomic(delivery, canonical(locked))
        source = source_archive.read_source(locked['source_id'])
        external = score_external(root, source, test, ruler, workers)
        summary = dict(experiment=exp, search_seed=search_seed, mode=mode, delivery=locked,
                       external=external, historical_ruler=inputs.external_ruler, cache_provenance=inputs.provenance)
        _atomic(report, canonical(summary))
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp', choices=('break_26r2', 'rescue_seed'), required=True)
    parser.add_argument('--mode', choices=('whitebox_race', 'legacy'), required=True)
    parser.add_argument('--seeds', default='2025,2026,2027')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--calibration-dir', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    try:
        seeds = [int(item) for item in args.seeds.split(',')]
        if len(set(seeds)) != len(seeds) or not all(0 <= seed < 2**32 for seed in seeds) or args.workers < 1:
            raise ValueError('require unique uint32 search seeds and positive workers')
        fixtures = load_fixtures()
        validate_fixtures(fixtures)
        sealed = load_ab_fixtures()
        if digest(canonical(sealed)) != PAYLOAD_SHA256:
            raise ValueError('sealed trial fixture changed')
        default_cache = ROOT / 'experiments' / 'eval_calibration'
        cache = args.calibration_dir or (default_cache if (default_cache / 'calibration_report.json').exists() else None)
        origin = validated_panel(cache, fixtures, sealed['calibration']) if args.exp == 'break_26r2' else None
        test = test_binding(DEFAULT_PROFILE)
        suite = args.out_dir.absolute() / args.exp / args.mode
        jobs = []
        for seed in seeds:
            inputs = setup_inputs(args.exp, seed, fixtures, sealed, origin)
            if (digest((ROOT / 'cef' / 'seeds' / 'tsp.py').read_text(encoding='utf-8'))
                    != fixtures['sources'][BASE]['sha256']):
                raise ValueError('workspace frozen seed differs from the trial binding')
            for cid, row in inputs.cases.items():
                if coordinate_hash(coordinates(row)) != cid or any(
                        r['seed'] != row['seed'] or not r['valid'] for key, r in inputs.cached.items() if key[1] == cid):
                    raise ValueError(f'training coordinate or cached evaluation seed mismatch: {cid}')
            race = RaceBoard({c: inputs.cases[c]['n'] for c in inputs.board}, inputs.for_scoring, seed)
            path = suite / f's{seed}'
            if path.resolve() != path:
                raise ValueError('trial output must not follow a symbolic link')
            ruler = fixtures['truth'][inputs.external_ruler]
            if set(ruler['cases']) != {row['id'] for row in test['instances']} or any(
                    ruler['cases'][row['id']]['reference'] != row['reference'] or
                    ruler['cases'][row['id']]['n'] != row['n'] for row in test['instances']):
                raise ValueError('external ruler does not match original TSPLIB60')
            print(f'{args.exp} | {args.mode} | seed={seed} | board={len(inputs.board)} | '
                  f'cached parent={len(inputs.board)} | waves={list(map(len, race.waves))} | '
                  f'workers={args.workers} | external=60 | {inputs.provenance} | {path}', flush=True)
            jobs.append((seed, path, inputs, race, ruler))
        if args.dry_run:
            return 0
        env = ROOT / '.env'
        load_env(env if env.exists() else None)
        valid = True
        for seed, path, inputs, race, ruler in jobs:
            report = run_seed(path, args.mode, args.exp, seed, args.workers, inputs, race, test, ruler)
            external = report['external']
            valid &= external['solver']['valid']
            print(f'Seed {seed} | delivery={report["delivery"]["source_id"][:8]} | '
                  f'TSPLIB60 Gap%={external["solver"]["mean_gap_pct"]} | delta_pp={external["delta_pp"]}', flush=True)
        return 0 if valid else 1
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'Single-round trial halted: {error}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
