"""Run independent zero-manual-data FCE training and blinded TSPLIB60 evaluation."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

from cef.cli import claim_owner, load_env
from cef.data import TSPLIB_METRIC, audit_test
from cef.fce import DEFAULT_PROFILE, FCE, model_config
from cef.fce_replay import RoundThree, reuse_external_cache
from cef.round_benchmark import evaluate_snapshot
from cef.store import Archive, canonical, digest
from cef.task_tools import _atomic
from runCEFOvernightV1 import benchmark_metrics


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / 'experiments' / 'cef_fce_trial'
SEED_PATH = ROOT / 'cef' / 'seeds' / 'tsp.py'
EXTERNAL_MANIFEST = ROOT / 'data' / 'tsplib60_original_distance_manifest.json'
STEPS = ['Cold synthetic board', 'Round 1', 'Round 2', 'Round 3', 'Round 4',
         'Independent TSPLIB60 evaluation']
EXTERNAL_SEED = 2025
EXTERNAL_SECONDS = 60.0
EVAL_SCOPES = ('champion', 'elites', 'all')
IMPLEMENTATION = [
    'runCEFFCE_TSP.py', 'runCEFOvernightV1.py', 'cef/fce.py', 'cef/fce_rules.py',
    'cef/fce_tools.py', 'cef/fce_measurements.py', 'cef/model.py', 'cef/tool_session.py',
    'cef/worker.py', 'cef/runner.py', 'cef/instance_design.py', 'cef/solver_progress.py',
    'cef/data.py', 'cef/round_benchmark.py', 'cef/tasks.py', 'cef/stable_selection.py',
    'cef/store.py', 'cef/ledger.py', 'cef/patch.py', 'cef/task_tools.py', 'cef/parallel.py', 'cef/fce_replay.py',
]

FORK_CHANGED_FILES = {'runCEFFCE_TSP.py', 'cef/fce.py', 'cef/fce_rules.py', 'cef/fce_tools.py',
                      'cef/fce_measurements.py', 'cef/tool_session.py', 'cef/fce_replay.py'}

# Only these exact pre-retry file versions can migrate to this runtime.
NETWORK_PREDECESSOR = {
    'cef/model.py': '26f4b0b2f5e7af0327b76c8779eddc2114c356c65ff9ca3e6845757f3977a28f',
    'cef/tool_session.py': 'aad18bf66018cf0093f387a2d0bd933c5705a9db96d5d8160048167c36d928d8',
    'runCEFFCE_TSP.py': 'a1285a1539c45d9ef2f6e59fcbc57091e080295095ca96c5e0562ad85475448c',
}


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _positive_workers(value):
    try:
        workers = int(value)
    except ValueError:
        workers = 0
    if workers < 1:
        raise argparse.ArgumentTypeError('workers must be a positive integer')
    return workers


def _search_seed(value):
    try:
        seed = int(value)
    except ValueError:
        seed = -1
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError('seed must be an unsigned 32-bit integer')
    return seed


def _runtime_identity(base, saved, override):
    bound = base if saved is None else saved
    workers = bound['profile']['workers'] if override is None else override
    identity = dict(base, profile=dict(base['profile'], workers=workers))
    normalized = dict(bound, profile=dict(bound['profile'], workers=workers))
    predecessor = dict(identity, implementation=dict(identity['implementation'], **NETWORK_PREDECESSOR))
    if normalized != identity and normalized != predecessor:
        raise ValueError('FCE runtime, profile or frozen seed changed; resume in the original checkout')
    return identity


def test_binding(profile, subset=None):
    material = _json(EXTERNAL_MANIFEST)
    rows = material['instances']
    if subset is not None:
        rows = [r for r in rows if r['id'] in subset]
    elif len(rows) != 60:
        raise ValueError('FCE external benchmark requires all 60 TSPLIB cases')
    audit_test('tsp', rows, tsplib_subset=subset)
    if any(row['evaluation_metric'] != TSPLIB_METRIC for row in rows):
        raise ValueError('FCE benchmark requires original integer edge distances')
    return dict(instances=rows, test_repeats=1,
                evaluation_seeds={r['id'] + ':0': EXTERNAL_SEED for r in rows})


def benchmark_plan(archive, eval_scope):
    stages = archive.of('round')
    roles = [dict(round=r['round'], champion=r['champion'], candidates=r['candidates'],
                  elites=(r.get('selection') or {}).get('ranking', []),
                  training_scores=(r.get('selection') or {}).get('scores', {})) for r in stages]
    for receipt in archive.of('archive_bootstrap'):
        entry = roles[receipt['round']]
        selection = receipt['selection']
        entry.update(historical_champion=entry['champion'], champion=selection['champion'],
                     elites=selection['ranking'], training_scores=selection['scores'])
    final = roles[-1]
    if eval_scope == 'champion':
        sources = [final['champion']]
    elif eval_scope == 'elites':
        sources = list(dict.fromkeys([*final['elites'], final['champion']]))
    elif eval_scope == 'all':
        sources = list(dict.fromkeys(sid for row in roles for sid in [*row['candidates'], row['champion']]))
    else:
        raise ValueError(f'unknown evaluation scope: {eval_scope}')
    return roles, sources


def benchmark(engine, test, *, subset=None, eval_scope='elites', cached_from=None):
    stages = engine.archive.of('round')
    if len(stages) != engine.profile['rounds'] + 1:
        raise ValueError('finish the training rounds before any external evaluation')
    roles, sources = benchmark_plan(engine.archive, eval_scope)
    if cached_from is not None:
        reuse_external_cache(cached_from, engine.root, sources)
    out = engine.root / 'external'
    _atomic(out / 'plan.json', canonical(dict(eval_scope=eval_scope, sources=sources,
                                              cases_per_source=len(test['instances']))))
    seconds = EXTERNAL_SECONDS if subset is None else engine.profile['seconds']
    config = dict(solver_time_limit_s=seconds, evaluation_workers=engine.profile['workers'])
    metrics = {}
    for sid in sources:
        print(f'External evaluation | source={sid} | cases={len(test["instances"])}', flush=True)
        measured = evaluate_snapshot(engine.archive.read_source(sid), config, test, out / 'by_source' / sid,
                                     retry_interrupted=True, tsplib_subset=subset, runtime_workers=True)
        metrics[sid] = benchmark_metrics(measured, test)
    _atomic(out / 'summary.json', canonical(dict(
        suite='TSPLIB60' if subset is None else 'TSPLIB smoke subset',
        comparison=roles, results=metrics, valid=all(r['valid'] for r in metrics.values()),
        eval_scope=eval_scope, search_seed=engine.profile['seed'], evaluation_seed=EXTERNAL_SEED,
        scope='external evaluation only; no training or promotion feedback')))
    return all(r['valid'] for r in metrics.values())


def run_path(value, *, seed=DEFAULT_PROFILE['seed']):
    if OUTPUT.resolve() != OUTPUT or OUTPUT.parent.resolve() != OUTPUT.parent:
        raise ValueError('FCE output root must not be linked')
    path = (value or OUTPUT / f's{seed}_{datetime.now():%Y%m%d_%H%M%S_%f}').absolute()
    if path.parent.resolve() != OUTPUT or path.resolve() != path:
        raise ValueError(f'--run-dir must be an unlinked immediate child of {OUTPUT}')
    # Prevent any nested directory junction or symlink from redirecting writes.
    if path.exists():
        for p in path.rglob('*'):
            if p.is_symlink() or p.is_dir() and p.resolve() != p:
                raise ValueError(f'linked path in FCE run: {p}')
    return path


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log

    def write(self, value):
        self.log.write(value)
        self.log.flush()
        return self.terminal.write(value)

    def flush(self):
        self.log.flush()
        self.terminal.flush()


def fork_checkpoint(parent, base):
    prior = _json(parent / 'fce_manifest.json')
    profile = prior['profile']
    expected = dict(base['profile'], protocol='fce_tsp_v2', workers=profile['workers'])
    if (profile != expected or prior['seed_source_sha256'] != base['seed_source_sha256']
            or prior['model'] != base['model'] or (parent / 'owner.lock').exists()
            or any(prior['implementation'].get(name) not in (sha, NETWORK_PREDECESSOR.get(name, sha))
                   for name, sha in base['implementation'].items()
                   if name not in FORK_CHANGED_FILES)):
        raise ValueError('fork requires an inactive legacy run with the same seed, model and evaluation contract')
    state = RoundThree(parent)
    base['fork'] = dict(source=parent.name, round=3, training=digest(canonical(state.training_records)),
                        measurements=digest(canonical(state.measurements)))
    base['profile'] = dict(base['profile'], workers=profile['workers'])
    return state


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--step', type=int, choices=range(6), help='run only the requested step')
    cli.add_argument('--run-dir', type=Path, help='reuse the same FCE run and resume its unfinished step')
    migration = cli.add_mutually_exclusive_group()
    migration.add_argument('--replay-r3', type=Path, help='rank historical R3 on its common measured training cases only')
    migration.add_argument('--fork-from-r3', type=Path, help='clone a legacy R3 checkpoint and run only R4 plus external evaluation')
    cli.add_argument('--workers', type=_positive_workers,
                     help='parallel case workers (default: 8 for new runs, saved value on resume)')
    cli.add_argument('--seed', type=_search_seed, help='training search seed (default: 2025 for a new run)')
    cli.add_argument('--eval-scope', choices=EVAL_SCOPES, default='elites', help='Step 5 solver set (default: elites)')
    cli.add_argument('--dry-run', action='store_true', help='validate and print without generating data or using the API')
    args = cli.parse_args(argv)
    if args.replay_r3:
        print(json.dumps(RoundThree(run_path(args.replay_r3)).replay(), indent=2))
        return 0
    parent = run_path(args.fork_from_r3) if args.fork_from_r3 else None
    requested = args.seed if args.seed is not None else DEFAULT_PROFILE['seed']
    root = run_path(args.run_dir or (OUTPUT / f'fork_r3_{datetime.now():%Y%m%d_%H%M%S_%f}' if parent else None),
                    seed=requested)
    steps = list(range(6)) if args.step is None else [args.step]
    seed_source = SEED_PATH.read_text(encoding='utf-8')
    base = dict(profile=DEFAULT_PROFILE, seed_source_sha256=digest(seed_source),
                model={r: model_config(r) for r in ('cold', 'thesis', 'antithesis', 'synthesis', 'frontier')},
                implementation={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in IMPLEMENTATION})
    binding = root / 'fce_manifest.json'
    if root.exists() and not binding.is_file() and any(root.iterdir()):
        raise ValueError('refusing nonempty directory without an FCE manifest')
    saved = _json(binding) if binding.is_file() else None
    if args.seed is None and saved is not None:
        requested = saved['profile']['seed']
    if saved and saved.get('fork') and parent is None:
        parent = run_path(OUTPUT / saved['fork']['source'])
    if args.seed is None and parent is not None and saved is None:
        requested = _json(parent / 'fce_manifest.json')['profile']['seed']
    base['profile'] = dict(DEFAULT_PROFILE, seed=requested)
    fork = None
    if parent is not None:
        if parent == root:
            cli.error('fork destination must differ from the original run')
        fork = fork_checkpoint(parent, base)
        if args.step is not None and args.step < 4:
            cli.error('R3 forks support Step 4 and Step 5 only')
        if args.step is None:
            steps = [4, 5]
    profile = _runtime_identity(base, saved, args.workers)['profile']
    completed = 4 if fork and saved is None else len(Archive(root / 'training', read_only=True).of('round'))
    if steps[0] > completed:
        cli.error('run earlier steps first or omit --step')
    print(f'FCE run: {root}', flush=True)
    if args.dry_run:
        if 5 in steps:
            test_binding(profile)
        print(f'DeepSeek Flash | algorithm thinking high | training seed={profile["seed"]} | '
              f'{profile["workers"]} workers | 60s/case | 64 synthetic cases | '
              f'TSPLIB60 seed={EXTERNAL_SEED}, scope={args.eval_scope}')
        if fork:
            if Archive(root / 'training', read_only=True).of('archive_bootstrap'):
                print('R3 fork | full-board selection complete; reuse saved measurements')
            else:
                coverage = fork.replay()['coverage']
                print(f'R3 fork | training cases missing: {sum(64 - n for n in coverage.values())}')
        for step in steps:
            print(f'Step {step} | {STEPS[step]} | {"complete" if step < completed else "pending"}')
        return 0
    if steps[0] < 5:
        env = ROOT / '.env'
        load_env(env if env.is_file() else None)
    if fork and saved is None:
        fork.clone(root, _runtime_identity(base, None, args.workers))
    else:
        root.mkdir(parents=True, exist_ok=True)
    lease = claim_owner(root)
    try:
        saved = _json(binding) if binding.is_file() else None
        identity = _runtime_identity(base, saved, args.workers)
        if saved != identity:
            _atomic(binding, canonical(identity))
        profile = identity['profile']
        with (root / 'progress.log').open('a', encoding='utf-8', buffering=1) as log:
            stream = Tee(sys.stdout, log)
            with redirect_stdout(stream), redirect_stderr(stream):
                try:
                    engine = FCE(root, profile, seed_source)
                    if fork and not engine.archive.of('archive_bootstrap'):
                        selection = engine.select_archive(fork.board, fork.elites, fork.stagnation)
                        engine.archive.add('archive_bootstrap', dict(round=3, selection=selection,
                                                                     counterexample=fork.replay_counterexample()))
                        print(f'R3 replay | champion={selection["champion"]} | parent={selection["next_parent"]}', flush=True)
                    for step in steps:
                        print(f'Step {step} | {STEPS[step]}', flush=True)
                        if step == 5:
                            return 0 if benchmark(engine, test_binding(profile), eval_scope=args.eval_scope,
                                                  cached_from=parent if fork else None) else 1
                        engine.step(step)
                except BaseException as exc:
                    print(f'FCE stopped | {type(exc).__name__}: {exc}', flush=True)
                    raise
    finally:
        lease.unlink()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
