"""Continue a completed four-round FCE TSP run for four more rounds in a sibling directory."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True

from cef.cli import claim_owner, load_env
from cef.fce import DEFAULT_PROFILE, FCE, model_config
from cef.store import Archive, canonical, digest
from cef.task_tools import _atomic
from runCEFFCE_TSP import (
    IMPLEMENTATION, ROOT, SEED_PATH, Tee, _json, _positive_workers, _runtime_identity,
    benchmark, run_path, test_binding,
)


LAST_ROUND = 8
FIRST_NEW_ROUND = 5


def frozen_identity(seed):
    return dict(profile=DEFAULT_PROFILE, seed_source_sha256=digest(seed),
                model={role: model_config(role) for role in ('cold', 'thesis', 'antithesis', 'synthesis', 'frontier')},
                implementation={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in IMPLEMENTATION})


def completed_rounds(root):
    rounds = Archive(root / 'training', read_only=True).of('round')
    if [row['round'] for row in rounds] != list(range(len(rounds))):
        raise ValueError(f'nonconsecutive FCE round receipts: {root}')
    return len(rounds)


def create_fork(parent, root, identity):
    # Publish the fork only once the training state and benchmark cache are complete.
    with TemporaryDirectory(prefix='.fce_fork_', dir=root.parent) as temporary:
        staged = Path(temporary) / 'run'
        staged.mkdir()
        for name in ('training', 'coordinates', 'measurements', 'rounds', 'external/by_source'):
            shutil.copytree(parent / name, staged / name)
        _atomic(staged / 'fce_manifest.json', canonical(identity))
        staged.rename(root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-run', type=Path, required=True, help='completed four-round FCE directory')
    parser.add_argument('--workers', type=_positive_workers, help='case concurrency; inherits the saved value')
    parser.add_argument('--dry-run', action='store_true', help='validate the continuation without writing or evaluating')
    args = parser.parse_args(argv)

    parent = run_path(args.from_run)
    root = run_path(parent.with_name(parent.name + '_r05_r08'))
    seed = SEED_PATH.read_text(encoding='utf-8')
    parent_manifest = _json(parent / 'fce_manifest.json')
    base = _runtime_identity(frozen_identity(seed), parent_manifest, None)
    if (parent / 'owner.lock').exists() or completed_rounds(parent) != FIRST_NEW_ROUND:
        raise ValueError('source must be an inactive, completed four-round FCE run')
    if _json(parent / 'external/summary.json').get('valid') is not True:
        raise ValueError('source TSPLIB60 evaluation is incomplete or invalid')
    base['profile'] = dict(base['profile'], rounds=LAST_ROUND)
    base['continuation'] = dict(parent=parent.name,
                                parent_manifest_sha256=digest(canonical(parent_manifest)),
                                launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    binding = root / 'fce_manifest.json'
    saved = _json(binding) if root.exists() else None
    identity = _runtime_identity(base, saved, args.workers)
    test = test_binding(identity['profile'])
    completed = completed_rounds(root) if saved is not None else FIRST_NEW_ROUND
    if not FIRST_NEW_ROUND <= completed <= LAST_ROUND + 1:
        raise ValueError('continuation has an invalid completed-round cursor')
    print(f'FCE continuation: {parent} -> {root}', flush=True)
    if args.dry_run:
        print(f'Completed rounds: 1–{completed - 1} | Workers: {identity["profile"]["workers"]}')
        for number in range(completed, LAST_ROUND + 1):
            print(f'Round {number} | pending')
        print('TSPLIB60 | reuse cached sources and evaluate any new source')
        return 0

    if completed <= LAST_ROUND:
        env = ROOT / '.env'
        load_env(env if env.is_file() else None)
    if saved is None:
        create_fork(parent, root, identity)
    lock = claim_owner(root)
    try:
        saved = _json(binding)
        identity = _runtime_identity(base, saved, args.workers)
        if identity != saved:
            _atomic(binding, canonical(identity))
        with (root / 'progress.log').open('a', encoding='utf-8', buffering=1) as log:
            stream = Tee(sys.stdout, log)
            with redirect_stdout(stream), redirect_stderr(stream):
                try:
                    engine = FCE(root, identity['profile'], seed)
                    for number in range(completed_rounds(root), LAST_ROUND + 1):
                        engine.step(number)
                    return 0 if benchmark(engine, test) else 1
                except BaseException as error:
                    print(f'FCE stopped | {type(error).__name__}: {error}', flush=True)
                    raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    raise SystemExit(main())
