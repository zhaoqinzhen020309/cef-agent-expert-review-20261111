"""Run the Stage-3 comparisons sequentially with checkpoints."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from .stage3_report import TSP_FINAL_REFERENCE, arm_folder, read_arm, read_json, read_suite, render
from .store import Archive, canonical, digest, durable_mkdir, process_lock
from .task_tools import _atomic


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUITE = Path('experiments/s3_full7_s2025')
TSP_FINAL_SUITE = Path('experiments/s3_v4_tsp_final')
TSP_FINAL_INIT = DEFAULT_SUITE / '01_ours'
TSP_FINAL_REUSE = Path('experiments/s3_v4_ours_sameinit_s2025')
ARMS = {
    '01_ours': ('--mode', 'exec_aware'),
    '02_blackbox': ('--mode', 'blackbox'),
    '03_best_of_n': ('--mode', 'best_of_n'),
    '04_no_whitebox': ('--mode', 'exec_aware', '--disable-whitebox'),
    '05_no_bp_comp': ('--mode', 'exec_aware', '--disable-blueprint-comp'),
    '06_raw_mean': ('--mode', 'exec_aware', '--scorer', 'raw_mean'),
    '07_legacy_seed': ('--mode', 'exec_aware', '--seed-source', 'cef/seeds/tsp.py'),
}
SAME_INIT_ARMS = {
    '01_ours_v4': ARMS['01_ours'],
    '02_blackbox': ARMS['02_blackbox'],
    '04_no_whitebox': ARMS['04_no_whitebox'],
    '05_no_summary': ('--mode', 'exec_aware', '--disable-archive-summary'),
    '06_borda': ('--mode', 'exec_aware', '--scorer', 'borda'),
    '07_raw_mean': ARMS['06_raw_mean'],
}
TSP_FINAL_ARMS = {
    TSP_FINAL_REFERENCE: ARMS['01_ours'],
    '02_blackbox_sameinit': SAME_INIT_ARMS['02_blackbox'],
    '04_no_whitebox_sameinit': SAME_INIT_ARMS['04_no_whitebox'],
    '05_no_summary_sameinit': SAME_INIT_ARMS['05_no_summary'],
    '06_borda_sameinit': SAME_INIT_ARMS['06_borda'],
    '07_raw_mean_sameinit': SAME_INIT_ARMS['07_raw_mean'],
    '08_ours_full_s2026': ARMS['01_ours'],
    '09_ours_full_s2027': ARMS['01_ours'],
    '10_best_of_n_v4': ARMS['03_best_of_n'],
    '11_legacy_seed_v4': ARMS['07_legacy_seed'],
}
TSP_FINAL_FRESH_SEEDS = {
    '08_ours_full_s2026': 2026,
    '09_ours_full_s2027': 2027,
    '10_best_of_n_v4': 2025,
    '11_legacy_seed_v4': 2025,
}
FINISHED = {'complete', 'external_invalid', 'validated'}


def suite_arms(tsp_final, init_from):
    if tsp_final:
        return TSP_FINAL_ARMS
    return SAME_INIT_ARMS if init_from is not None else ARMS


def arm_command(folder, name, args):
    seed = TSP_FINAL_FRESH_SEEDS.get(name, args.seed)
    options = suite_arms(args.tsp_final, args.init_from)[name]
    command = [sys.executable, '-Bu', '-m', 'cef.stage3_evolve', '--run-dir', str(folder / name),
               '--workers', str(args.workers), '--search-seed', str(seed), '--rounds', str(args.rounds),
               '--total-token-budget', str(args.total_token_budget), '--max-case-evals', str(args.max_case_evals),
               '--per-round-tokens', '0', '--eval-external', *options]
    if args.tsp_final and '--scorer' not in options:
        command.extend(('--scorer', 'relative_best'))
    if args.init_from is not None and name not in TSP_FINAL_FRESH_SEEDS:
        command.extend(('--init-from', str(args.init_from)))
    return command + (['--dry-run'] if args.dry_run else [])


def launch_arm(command):
    return subprocess.run(command, cwd=ROOT, check=False).returncode


def refresh(root, identity, checkpoints, arms):
    rows = {}
    for name, row in arms.items():
        rows[name] = dict(checkpoints[name], status=row['status'], source_id=row.get('source_id'),
                          rounds=row.get('round_count', 0),
                          initial_admitted=row.get('initial_admissions', 0), admitted=row.get('admissions', 0),
                          billed_tokens=row.get('billed_tokens'), case_evals=row.get('case_evals'),
                          solver_cpu_s=row.get('cpu_s'), wall_s=row.get('wall_s'),
                          external_valid=sum(case['valid'] for case in row.get('cases', {}).values()),
                          external_count=len(row.get('cases', {})),
                          mean_gap_pct=row.get('external', {}).get('mean_gap_pct'))
        if row.get('error'):
            rows[name]['error'] = row['error']
    _atomic(root / 'suite_progress.json', canonical(dict(config=identity, arms=rows)), durable=True)
    _atomic(root / 'LEADERBOARD.txt', render(arms), durable=True)


def run_suite(root, args, selected, launch):
    if root.resolve() != root or (root / 'training').exists():
        raise ValueError('Use an unlinked suite directory, separate from individual runs')
    durable_mkdir(root)
    with process_lock(root / '.stage3.lock'):
        return run_queue(root, args, selected, launch)


def same_init_plan(root, args):
    from . import stage3_evolve

    initial = stage3_evolve.initial_identity(args.init_from)
    profile = dict(seed=args.seed, workers=args.workers, seconds=stage3_evolve.SECONDS)
    if initial['task'] != 'tsp' or initial['dry_run'] or initial['profile'] != profile:
        raise ValueError('--init-from must use the same real TSP board, search seed and worker count')
    material = stage3_evolve.Stage3Materials('tsp', args.seed, dry_run=False)
    snapshot, same_host = stage3_evolve.init_plan(args, material, profile)
    metadata = snapshot['metadata']
    if not (args.dry_run or same_host):
        raise ValueError('--init-from requires the original measurement hardware')
    boards = {}
    legacy_hash = None
    if args.tsp_final:
        for seed in sorted({args.seed, *TSP_FINAL_FRESH_SEEDS.values()}):
            board = material if seed == args.seed else stage3_evolve.Stage3Materials('tsp', seed, dry_run=False)
            if board.frozen is None or len(board.cases) != 64 or {r['seed'] for r in board.cases.values()} != {seed}:
                raise ValueError(f'Search seed {seed} requires its embedded, fixed 64-case board and solver seed')
            if args.dry_run:
                for case in board.cases:
                    board.instance(case)  # Reconstruct the actual inputs and verify the stored coordinate hashes.
            boards[seed] = dict(origin=board.origin, sha256=digest(canonical(list(board.cases.items()))))
        source = (ROOT / ARMS['07_legacy_seed'][-1]).read_text(encoding='utf-8')
        stage3_evolve.check_source(source, stage3=dict(allow_scientific=False))
        legacy_hash = digest(source)
    for name, flags in suite_arms(args.tsp_final, args.init_from).items():
        folder = arm_folder(root, name, args.reuse_ours)
        if folder.resolve() != folder:
            raise ValueError(f'Unlinked arm directory required: {folder}')
        rows = Archive(folder / 'training', read_only=True).of('stage3_identity')
        reused = folder != root / name
        if not rows:
            if reused:
                raise ValueError('--reuse-ours requires a completed Stage-3 v4 run')
            continue
        independent = name in TSP_FINAL_FRESH_SEEDS
        seed = TSP_FINAL_FRESH_SEEDS.get(name, args.seed)
        expected = dict(version=stage3_evolve.VERSION, task='tsp', profile=dict(profile, seed=seed),
                        dry_run=False, seed_source=legacy_hash if '--seed-source' in flags else 'zero',
                        board_sha256=boards[seed]['sha256'] if independent else metadata['board_sha256'],
                        rounds=args.rounds, per_round_tokens=0, total_token_budget=args.total_token_budget,
                        max_case_evals=args.max_case_evals, mode=flags[1], allow_scientific=False,
                        disable_whitebox='--disable-whitebox' in flags,
                        disable_archive_summary='--disable-archive-summary' in flags,
                        scorer=flags[3] if '--scorer' in flags else 'relative_best')
        if len(rows) != 1 or any(rows[0].get(key) != val for key, val in expected.items()):
            raise ValueError(f'{name}: frozen run settings differ from the suite')
        inherited = dict(rows[0].get('init_from') or {})
        if reused:
            # A read-only copy of the completed reference can live at a different path.
            inherited['source_dir'] = metadata['source_dir']
        if inherited != ({} if independent else metadata):
            raise ValueError(f'{name}: initialization provenance differs')
    if args.reuse_ours and read_arm(args.reuse_ours)['status'] != 'complete':
        raise ValueError('--reuse-ours requires a locked winner with 60 legal TSPLIB60 receipts')
    return metadata, same_host, boards


def run_queue(root, args, selected, launch):
    identity = {key: getattr(args, key) for key in
                ('workers', 'seed', 'rounds', 'total_token_budget', 'max_case_evals', 'dry_run')}
    configuration = suite_arms(args.tsp_final, args.init_from)
    if args.init_from is not None:
        metadata, _, boards = same_init_plan(root, args)
        identity.update(init_from=str(args.init_from), snapshot_sha256=metadata['snapshot_sha256'],
                        reuse_ours=str(args.reuse_ours) if args.reuse_ours else None)
        if args.tsp_final:
            identity.update(tsp_final=True, board_sha256={str(seed): row['sha256'] for seed, row in boards.items()})
    progress = read_json(root / 'suite_progress.json')
    if progress and progress['config'] != identity:
        raise ValueError('Suite settings are frozen. Resume with the original settings or use another --suite-dir.')
    checkpoints = {name: progress.get('arms', {}).get(name, {}) for name in configuration}
    arms = read_suite(root, checkpoints, reuse_ours=args.reuse_ours)
    refresh(root, identity, checkpoints, arms)
    failures = 0
    for name in selected:
        if args.reuse_ours and arm_folder(root, name, args.reuse_ours) == args.reuse_ours:
            if arms[name]['status'] != 'complete':
                raise ValueError(f'{name}: the read-only external result is unavailable')
        if arms[name]['status'] in FINISHED:
            print(f"Suite | {name} | skip {arms[name]['status']}", flush=True)
            failures += arms[name]['status'] == 'external_invalid'
            continue
        command = arm_command(root, name, args)
        print(f'Suite | {name} | {" ".join(command[3:])}', flush=True)
        started = checkpoints[name].get('started_at', time.time())
        checkpoints[name] = dict(status='running', started_at=started)
        arms[name]['status'] = 'running'
        refresh(root, identity, checkpoints, arms)
        error = None
        try:
            code = launch(command)
        except KeyboardInterrupt:
            code = 130
        except Exception as exc:
            code, error = 1, f'{type(exc).__name__}: {exc}'
        status = 'interrupted' if code in (-2, 130) else 'failed' if code else 'locked'
        checkpoints[name].update(status=status, exit_code=code)
        arms = read_suite(root, checkpoints, reuse_ours=args.reuse_ours)
        row = arms[name]
        if row['status'] not in FINISHED:
            row['status'] = 'interrupted' if status == 'interrupted' else 'failed'
            row['error'] = row.get('error') or error or f'Exit {code}. External benchmark incomplete.'
            checkpoints[name].update(status=row['status'], error=row['error'])
        refresh(root, identity, checkpoints, arms)
        print(f'Suite | {name} | {row["status"]} | exit={code}', flush=True)
        if status == 'interrupted':
            return 130
        failures += row['status'] not in ('complete', 'validated')
    print(f'Suite | finished | failed_or_invalid={failures} | {root / "LEADERBOARD.txt"}', flush=True)
    return int(bool(failures))


def main(argv=None, *, launch=launch_arm):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tsp-final', action='store_true', help='run the sealed v4 TSP queue')
    parser.add_argument('--suite-dir', type=Path)
    parser.add_argument('--init-from', type=Path, help='same-init comparison from three frozen initial solvers')
    parser.add_argument('--reuse-ours', type=Path, help='use the already completed main run read-only')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--total-token-budget', type=int, default=1200000)
    parser.add_argument('--max-case-evals', type=int, default=768)
    parser.add_argument('--only', help='comma-separated arm names')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.tsp_final:
        args.init_from = args.init_from or TSP_FINAL_INIT
        args.reuse_ours = args.reuse_ours or TSP_FINAL_REUSE
        args.suite_dir = args.suite_dir or TSP_FINAL_SUITE
    same_init = args.init_from is not None
    args.allow_scientific = False
    if args.workers is None:
        args.workers = 16 if args.tsp_final else 8
    if args.rounds is None:
        args.rounds = 0 if same_init else 8
    if args.suite_dir is None:
        args.suite_dir = Path(f'experiments/s3_v4_sameinit_s{args.seed}') if same_init else DEFAULT_SUITE
    if args.tsp_final and (args.seed, args.workers, args.rounds, args.max_case_evals, args.total_token_budget) != (
            2025, 16, 0, 768, 1200000):
        parser.error('--tsp-final uses seed 2025, 16 workers, no round cap, 768 cases and 1200000 tokens')
    root = args.suite_dir.absolute()
    if args.reuse_ours and not same_init:
        parser.error('--reuse-ours requires --init-from')
    if args.rounds < 0 or min(args.workers, args.total_token_budget, args.max_case_evals) < 1:
        parser.error('rounds must be nonnegative; workers and budgets must be positive')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be an unsigned 32-bit integer')
    configuration = suite_arms(args.tsp_final, args.init_from)
    requested = {name.strip() for name in args.only.split(',')} if args.only is not None else set(configuration)
    if requested - configuration.keys():
        parser.error('--only must use names from ' + ', '.join(configuration))
    selected = [name for name in configuration if name in requested]
    if same_init:
        args.init_from = args.init_from.resolve(strict=True)
        if args.reuse_ours:
            args.reuse_ours = args.reuse_ours.resolve(strict=True)
        for source in (args.init_from, args.reuse_ours):
            if source is not None and (source.is_relative_to(root.resolve()) or root.resolve().is_relative_to(source)):
                parser.error('use separate directories for the suite and the source runs')
    if args.dry_run and same_init:
        from .stage3_evolve import run_external

        metadata, same_host, boards = same_init_plan(root, args)
        external = run_external(None, args, dict(source_id=None))
        print(f"Suite dry-run | target={root} | same_hardware={same_host} | external={external['count']} cases"
              f" | external_seed={external['evaluation_seed']}")
        for seed, board in boards.items():
            print(f"Development board | search_seed={seed} | solver_seed={seed} | 64 verified cases"
                  f" | origin={board['origin']} | sha256={board['sha256']}")
        print(f"Common initialization | cases={metadata['charged_case_evals']} | tokens={metadata['billed_tokens']}"
              f" | remaining_cases={args.max_case_evals - metadata['charged_case_evals']}"
              f" | snapshot={metadata['snapshot_sha256']}")
        for name in selected:
            row = read_arm(arm_folder(root, name, args.reuse_ours))
            if row['status'] in FINISHED:
                print(f"Suite | {name} | skip {row['status']} | {row.get('source_id')}")
            else:
                command = arm_command(root, name, args)
                display = subprocess.list2cmdline(command) if sys.platform == 'win32' else shlex.join(command)
                print(f'Suite | {name} | {display}')
        return 0
    if args.dry_run:
        print(f'Suite dry-run | target={root} | isolated temporary directory', flush=True)
        with TemporaryDirectory(prefix='cef_stage3_suite_') as scratch:
            return run_suite(Path(scratch).resolve(), args, selected, launch)
    return run_suite(root, args, selected, launch)


if __name__ == '__main__':
    raise SystemExit(main())
