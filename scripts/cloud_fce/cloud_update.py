"""Validate and install an FCE Python-only release under the shell runtime lock."""

import argparse
from datetime import datetime
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
ENTRIES = {'runCEFFCE_TSP.py', 'runCEFSeedTSPLIB60.py'}
ROOT_CODE = ENTRIES | {'runCEFFCEExtend_TSP.py', 'runCEFOvernightV1.py', 'status_fce.py',
                       'cloud_update.py', 'compare_tsplib60.py'}
ALLOWED = re.compile(r'(?:cef/(?:seeds/)?\w+|tests/(?:test_cef_fce\w*|test_stage3_(?:evolve|contract)))\.py\Z')


def require_idle():
    result = subprocess.run(['pgrep', '-f', r'runCEFFCE_TSP[.]py|runCEFSeedTSPLIB60[.]py|cef[.]stage3_evolve'],
                            text=True, capture_output=True)
    if result.returncode not in (0, 1):
        raise RuntimeError('pgrep could not check local processes')
    for pid in result.stdout.split():
        proc = Path('/proc') / pid
        try:
            cwd = (proc / 'cwd').resolve(strict=True)
            args = (proc / 'cmdline').read_bytes().decode('utf-8', 'replace').split('\0')
        except FileNotFoundError:
            continue
        except PermissionError:
            raise RuntimeError(f'Cannot verify candidate process {pid}; update stopped') from None
        module_running = cwd == ROOT and any(
            a == '-m' and b == 'cef.stage3_evolve' for a, b in zip(args, args[1:]))
        if module_running or any(Path(arg).name in ENTRIES and (cwd / arg).resolve().parent == ROOT for arg in args[1:]):
            raise RuntimeError(f'FCE is running in this project (PID {pid}); update stopped')


def payload(bundle, staging):
    paths = []
    with ZipFile(bundle) as archive:
        seen = set()
        size = 0
        for item in archive.infolist():
            name = item.filename
            path = PurePosixPath(name)
            if (name in seen or name != path.as_posix() or item.is_dir()
                    or stat.S_ISLNK(item.external_attr >> 16)
                    or (name not in ROOT_CODE and not ALLOWED.fullmatch(name))):
                raise ValueError(f'Unexpected path in Python update archive: {name}')
            seen.add(name)
            size += item.file_size
            if size > 20_000_000:
                raise ValueError('Python update exceeds 20 MB uncompressed')
            dest = staging.joinpath(*path.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(item))
            paths.append(Path(*path.parts))
    if not paths:
        raise ValueError('Empty Python update')
    return paths


def install(bundle):
    require_idle()
    backup_root = ROOT / '.code_backups'
    if backup_root.resolve() != backup_root:
        raise ValueError('Backup directory must be local and unlinked')
    backup_root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='.update-', dir=backup_root) as work:
        scratch = Path(work)
        staged = scratch / 'staged'
        staged.mkdir()
        # Copy only what is needed for offline validation. No experiments or credentials.
        for directory in ('cef', 'tests', 'data'):
            shutil.copytree(ROOT / directory, staged / directory,
                            ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
        if (ROOT / 'agent_ahd').is_dir():
            shutil.copytree(ROOT / 'agent_ahd', staged / 'agent_ahd', ignore=shutil.ignore_patterns('__pycache__'))
        for name in ROOT_CODE:
            if (ROOT / name).is_file():
                shutil.copy2(ROOT / name, staged / name)
        paths = payload(bundle, staged)
        for path in paths:
            if (ROOT / path).resolve() != ROOT / path:
                raise ValueError(f'Update would follow a linked file or directory: {path}')
        checks = [('-m', 'pytest', '-q', '-p', 'no:cacheprovider', 'tests'),
                  ('runCEFFCE_TSP.py', '--dry-run'), ('runCEFSeedTSPLIB60.py', '--dry-run')]
        if (staged / 'cef' / 'stage3_evolve.py').exists():
            checks += [('-m', 'cef.stage3_evolve', '--mode', mode, '--dry-run', '--eval-external')
                       for mode in ('exec_aware', 'blackbox', 'best_of_n')]
        for arguments in checks:
            subprocess.run([sys.executable, '-B', *arguments], cwd=staged, check=True)
        require_idle()
        backup = backup_root / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        backup.mkdir()
        for path in paths:
            target = ROOT / path
            if target.exists():
                previous = backup / path
                previous.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, previous)
        installed = []
        try:
            for path in paths:
                target = ROOT / path
                target.parent.mkdir(parents=True, exist_ok=True)
                (staged / path).replace(target)
                installed.append(path)
        except BaseException:
            for path in reversed(installed):
                previous = backup / path
                target = ROOT / path
                if previous.exists():
                    temporary = scratch / 'restore.py'
                    shutil.copy2(previous, temporary)
                    temporary.replace(target)
                else:
                    target.unlink()
            raise
    print(f'Update passed for {len(paths)} Python files. Backup: {backup}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    args = parser.parse_args()
    try:
        install(args.bundle.resolve(strict=True))
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'Update stopped: {error}\n')


if __name__ == '__main__':
    main()
