"""Assemble and scan the independent external baseline release."""

import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'dist_cloud' / 'cef_baselines_full_newserver.zip'
MOUNT = re.compile(rb'(?i)(?<![a-z0-9])[A-Z]:(?:\\{1,2}|/)[a-z0-9_.-]+(?:\\{1,2}|/)')
SECRET = re.compile(
    rb"(?i)(?:sk-[A-Za-z0-9_-]{24,}|gh[pousr]_[A-Za-z0-9_]{25,}|github_pat_[A-Za-z0-9_]{24,}"
    rb"|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    rb"|(?:apikey|api_key|access_token)\s*[:=]\s*[\"'][A-Za-z0-9_-]{24,})"
)
VENDORS = ('third_party/textgrad/', 'third_party/gepa/', 'third_party/ShinkaEvolve/')


def scan(name, data):
    if any(part == '.git' or part == '.env' or part.startswith('.env.')
           for part in Path(name).parts) or name.startswith(('experiments/', 'dist_cloud/')):
        raise ValueError(f'prohibited release file: {name}')
    for label, pattern in [('credential', SECRET), ('local disk path', MOUNT)]:
        for match in pattern.finditer(data):
            line = data[:match.start()].count(b'\n') + 1
            raise ValueError(f'{label} match in {name} line {line}')


def index_files():
    git = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT)
    return [name.decode('utf-8') for name in git.split(b'\0') if name]


def stage_blobs(names):
    for name in names:
        yield name, subprocess.check_output(['git', 'show', ':' + name], cwd=ROOT)


def build(output):
    contents = {}
    for name in index_files():
        core = name.startswith('cef/') and (name.count('/') == 1 and name.endswith('.py')
                                            or name.startswith('cef/baselines_ext/'))
        if core or name.startswith(VENDORS) or name == 'tests/test_baselines_ext_alignment.py':
            contents[name] = (ROOT / name).read_bytes()
        elif name.startswith('scripts/cloud_baselines/') and name.endswith('.sh'):
            contents[Path(name).name] = (ROOT / name).read_bytes().replace(b'\r\n', b'\n')
    for name, data in contents.items():
        scan(name, data)
    output.parent.mkdir(parents=True, exist_ok=True)
    scratch = output.with_suffix('.tmp')
    with ZipFile(scratch, 'w') as archive:
        for name, data in sorted(contents.items()):
            member = ZipInfo(name)
            member.create_system = 3
            member.external_attr = (0o100755 if name.endswith('.sh') else 0o100644) << 16
            archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=7)
    with ZipFile(scratch) as archive:
        if archive.testzip() is not None:
            raise ValueError('release archive CRC error')
    scratch.replace(output)
    print(f'{output.name} {output.stat().st_size} bytes SHA256 {sha256(output.read_bytes()).hexdigest()}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RELEASE)
    parser.add_argument('--scan-staged', action='store_true')
    args = parser.parse_args()
    if args.scan_staged:
        raw = subprocess.check_output(['git', 'diff', '--cached', '--name-only', '-z'], cwd=ROOT)
        names = [name.decode('utf-8') for name in raw.split(b'\0') if name]
        for name, data in stage_blobs(names):
            scan(name, data)
        print(f'Scanned {len(names)} staged files')
    else:
        build(args.output)


if __name__ == '__main__':
    main()
