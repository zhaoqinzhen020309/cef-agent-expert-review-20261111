"""Build small Linux FCE releases from an isolated staging directory."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = Path(__file__).with_name('cloud_fce')
CORE = ('__init__', 'errors', 'fce', 'fce_rules', 'fce_tools', 'fce_measurements', 'fce_replay',
        'tool_session', 'ledger', 'store', 'patch', 'runner', 'worker', 'solver_progress', 'parallel', 'process_cpu',
        'round_benchmark', 'cloud_results', 'run_cloud_suite',
        'eval_calib_fixtures', 'eval_calib_selectors', 'run_eval_calibration',
        'ab_single_round_fixtures', 'run_ab_single_round', 'fce_whitebox_race', 'fce_whitebox_tools',
        'fce_whitebox_sandbox', 'fce_whitebox_profile', 'fce_counterexample_witness',
        'run_staged_validation', 'stage3_evolve', 'stage3_rules', 'stage3_tools',
        'run_stage3_suite', 'stage3_report', 'tasks', 'cvrp_data')
RELEASE_SCRIPTS = ('setup_ubuntu.sh', 'start_tmux.sh', 'update_code.sh', 'cloud_common.sh')
RULER_PATH = 'benchmarks/historical_tsplib60_rulers.json'
METRIC = 'tsplib_original_distance_v1'
DISALLOWED_PATH = re.compile(rb'\b[c-eC-E]:[\\/]')
CREDENTIAL = re.compile(rb'(?i)(?:sk-[0-9a-z_-]{24,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)')


def content(path):
    return path.read_text(encoding='utf-8-sig')


def output(staging, name, text):
    path = staging / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8', newline='\n')


def j(path):
    return json.loads(content(path))


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def declarations(path, names, *, in_class=None):
    source = content(ROOT / path)
    tree = ast.parse(source)
    nodes = next(n.body for n in tree.body if isinstance(n, ast.ClassDef) and n.name == in_class) if in_class else tree.body
    by_name = {}
    lines = source.splitlines(keepends=True)
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            by_name[node.name] = node
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            by_name[node.targets[0].id] = node
    return '\n\n'.join(''.join(lines[by_name[name].lineno - 1:by_name[name].end_lineno]).rstrip()
                       for name in names) + '\n'


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f'cloud build expected one source match for {before!r}')
    return source.replace(before, after)


def stage_code(staging, rulers):
    for name in CORE:
        relative = f'cef/{name}.py'
        source = content(ROOT / relative)
        if name == 'fce':
            source = replace_once(source, 'request_timeout_s=30 if smoke else 600',
                                  'request_timeout_s=30 if smoke else 240')
        output(staging, relative, source)
    for relative in ('cef/seeds/tsp.py', 'cef/seeds/cvrp.py', 'cef/seeds/fssp.py',
                     'runCEFFCEExtend_TSP.py', 'run_cloud_suite.py'):
        output(staging, relative, content(ROOT / relative))
    for file in sorted((ROOT / 'tests').glob('test_cef_fce*.py')):
        output(staging, 'tests/' + file.name, content(file))
    for name in ('test_stage3_evolve.py', 'test_stage3_contract.py'):
        output(staging, 'tests/' + name, content(ROOT / 'tests' / name))
    for name in ('cloud_tsplib.py', 'cloud_deadline.py'):
        output(staging, 'cef/' + name, content(TEMPLATES / name))
    for name in ('status_fce.py', 'cloud_update.py', 'compare_tsplib60.py'):
        output(staging, name, content(TEMPLATES / name))
    output(staging, 'runCEFSeedTSPLIB60.py', content(TEMPLATES / 'seed_entry.py'))
    portable_rulers = json.dumps(rulers, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    output(staging, 'cef/cloud_rulers.py', '# Generated from ' + RULER_PATH + '\nRULERS_JSON = '
           + repr(portable_rulers) + '\n')

    exports = {
        'cef/cli.py': ('import os, sys, time\nfrom pathlib import Path', ('load_env', 'claim_owner')),
        'cef/task_tools.py': ('import os, uuid', ('_atomic', '_schema')),
        'cef/billing.py': ('', ('token_usage',)),
        'cef/config.py': ('import hashlib\nfrom pathlib import Path', ('file_hash',)),
        'cef/data.py': ('from .cloud_tsplib import file_hash',
                        ('TSPLIB29', 'TSPLIB60', 'TSPLIB_METRIC', 'UNROUNDED_TSPLIB_METRIC', 'audit_test')),
        'cef/stable_selection.py': ('import math, statistics', ('relative_score', 'ObjectiveAdapter')),
        'cef/instance_design.py': ('import ast\nimport numpy as np\nfrom .runner import Runner',
                                   ('validate_coordinates', 'CoordinateAdapter', 'check_generator', 'generate_coordinates')),
        'runCEFOvernightV1.py': ('import statistics', ('benchmark_metrics',)),
    }
    for path, (imports, names) in exports.items():
        output(staging, path, imports + '\n\n' + declarations(path, names))

    model = declarations('cef/model.py', ('sanitize_identity', 'complete_usage', 'native_output_limit',
                                          'complete_native_action', 'native_transport_failure'))
    model = replace_once(model, 'APIConnectionError, TimeoutError))',
                         'APIConnectionError, TimeoutError, asyncio.TimeoutError))')
    header = ('import asyncio, json, os, time, urllib.parse\n'
              'import httpx\nfrom openai import AsyncOpenAI, DefaultAsyncHttpxClient, APIConnectionError, APIStatusError\n'
              'from .patch import digest\nfrom .store import canonical\nfrom .ledger import BudgetError\n'
              'from .billing import token_usage\nfrom .errors import exception_chain\n'
              'from .cloud_deadline import async_timeout, network_timeouts, receive_with_deadline\n\n')
    body = declarations('cef/model.py', ('__init__', '_receive_native', 'exchange', '_settle_usage'), in_class='Model')
    body = replace_once(body, 'async with asyncio.timeout(timeout):', 'async with async_timeout(timeout):')
    body = replace_once(body, 'max_retries=0,timeout=timeout,', 'max_retries=0,timeout=network_timeouts(timeout),')
    body = replace_once(body, 'asyncio.run(self._receive_native(request,timeout,state))',
                        'receive_with_deadline(self._receive_native, request, timeout, state)')
    output(staging, 'cef/model.py', header + model + '\n\nclass Model:\n'
           '    automatic_network_recovery = True\n\n' + body)

    launcher = content(ROOT / 'runCEFFCE_TSP.py')
    launcher = replace_once(launcher, "'cef/parallel.py', 'cef/fce_replay.py',",
                            "'cef/parallel.py', 'cef/fce_replay.py',\n"
                            "    'cef/cli.py', 'cef/errors.py', 'cef/billing.py', 'cef/cloud_deadline.py', 'cef/cloud_tsplib.py',")
    output(staging, 'runCEFFCE_TSP.py', launcher)


def stage_data(staging):
    import numpy as np
    from cloud_fce.cloud_tsplib import matrix_hash, read_matrix

    source = j(ROOT / 'data/tsplib60_original_distance_manifest.json')
    rows = []
    for row in source['instances']:
        identifier = row['id']
        name = f'data/tsplib60/{identifier}.tsp'
        coords = content(ROOT / 'data/raw/tsplib' / f'{identifier}.tsp')
        matrix = read_matrix(coords, row['n'])
        original = Path(row['path']).resolve(strict=True)
        if not original.is_relative_to(ROOT) or hashlib.sha256(original.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'frozen matrix binding changed: {identifier}')
        with np.load(original, allow_pickle=False) as saved:
            if not np.array_equal(matrix, saved['distance_matrix']):
                raise ValueError(f'coordinate reconstruction differs from frozen matrix: {identifier}')
        output(staging, name, coords)
        rows.append(dict(id=identifier, n=row['n'], reference=row['reference'], split='test',
                         evaluation_metric=METRIC, path=name, sha256=hashlib.sha256(coords.encode()).hexdigest(),
                         matrix_sha256=matrix_hash(matrix)))
    if len(rows) != 60:
        raise ValueError('expected 60 coordinate/matrix bindings')
    output(staging, 'data/tsplib60_original_distance_manifest.json', dump(dict(suite='TSPLIB60', metric=METRIC,
                                                                            instances=rows)))
def historical_rulers(rows):
    exp = ROOT / 'experiments'
    v1 = exp / 'cef_v1_trial/s2025_20261124_224530_297183/external'
    old = exp / 'cef_fce_trial/s2025_20261125_204106_247747/external'
    new = exp / 'cef_fce_trial/s2025_20261126_142436_956342/external'
    fork = exp / 'cef_fce_trial/fork_r3_20261127_101859_282320/external'
    v1_roles = {r['arm']: r for r in j(v1 / 'summary.json')['rounds'] if r['round'] == 4}
    new_roles = {r['round']: r for r in j(new / 'summary.json')['comparison']}
    def at(folder, sid):
        return folder / 'by_source' / sid / 'summary.json'
    seed = new_roles[0]['champion']
    targets = {
        'Frozen Seed': exp / 'cef_seed_tsplib60/s2025_20261124_224530_297183' / seed / 'summary.json',
        'CEF v1.0 F4': at(v1, v1_roles['fix']['incumbent']['source_hash']),
        'CEF v1.0 D3': at(v1, v1_roles['dyn']['incumbent']['source_hash']),
        'FCE v2.0 final': at(old, j(old / 'summary.json')['comparison'][-1]['champion']),
        'FCE v2.1 R2': at(new, new_roles[2]['champion']),
        'FCE v2.1 R3 draft': at(new, next(sid for sid in new_roles[3]['candidates'] if sid.startswith('fdfaaf18'))),
        'FCE R4 f7beab37': at(fork, next(sid for sid in j(fork / 'summary.json')['results']
                                        if sid.startswith('f7beab37'))),
    }
    refs = {row['id']: row for row in rows}
    rulers = {}
    for label, path in targets.items():
        result = j(path)
        if not result['valid'] or result['count'] != 60 or result['evaluation_metric'] != METRIC:
            raise ValueError(f'invalid historical ruler: {label}')
        cases = {}
        for record in result['cases']:
            cid = record['instance_id']
            objective, ref = int(record['objective']), int(record['reference'])
            gap = record['gap_pct']
            if (not record['valid'] or record['objective'] != objective or record['reference'] != ref
                    or ref != refs[cid]['reference'] or record['seed'] != 2025
                    or not math.isclose(gap, 100 * (objective / ref - 1), abs_tol=1e-10)):
                raise ValueError(f'historical integer result differs: {label} / {cid}')
            cases[cid] = dict(n=refs[cid]['n'], reference=ref, objective=objective, gap_pct=gap)
        if (len(result['cases']) != 60 or set(cases) != set(refs)
                or not math.isclose(result['mean_gap_pct'], fmean(x['gap_pct'] for x in cases.values()))):
            raise ValueError(f'historical ruler completeness check failed: {label}')
        rulers[label] = dict(source_sha256=result['source_hash'], mean_gap_pct=result['mean_gap_pct'], cases=cases)
    return dict(suite='TSPLIB60', evaluation_metric=METRIC, seed=2025, seconds_per_case=60, rulers=rulers)


def zip_release(staging, target, *, code_only):
    # The deployed updater accepts modules below cef/ but has a fixed root allowlist.
    files = sorted(p for p in staging.rglob('*') if p.is_file()
                   and (not code_only or (p.suffix == '.py' and p != staging / 'run_cloud_suite.py')))
    temp = staging.parent / target.name
    with ZipFile(temp, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            name = path.relative_to(staging).as_posix()
            body = path.read_bytes()
            if b'\r' in body or DISALLOWED_PATH.search(body) or CREDENTIAL.search(body):
                raise ValueError(f'nonportable text or credential pattern in {name}')
            if path.suffix == '.py':
                ast.parse(body, filename=name, feature_version=(3, 10))
            item = ZipInfo(name)
            item.create_system = 3
            item.external_attr = (0o100755 if path.suffix == '.sh' else 0o100644) << 16
            archive.writestr(item, body, compress_type=ZIP_DEFLATED, compresslevel=9)
    temp.replace(target)
    print(f'{target} | {target.stat().st_size:,} bytes | {len(files)} files')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code-only', action='store_true', help='build updates without reading historical data')
    parser.add_argument('--refresh-rulers', action='store_true', help='rebuild rulers from archived benchmark records')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist_cloud')
    args = parser.parse_args()
    if args.refresh_rulers:
        manifest = j(ROOT / 'data/tsplib60_original_distance_manifest.json')
        output(ROOT, RULER_PATH, dump(historical_rulers(manifest['instances'])))
    rulers = j(ROOT / RULER_PATH)
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.cef_cloud_', dir=target) as scratch:
        staging = Path(scratch) / 'bundle'
        stage_code(staging, rulers)
        if not args.code_only:
            stage_data(staging)
            output(staging, RULER_PATH, dump(rulers))
            for name in (*RELEASE_SCRIPTS, 'requirements_fce.txt'):
                output(staging, name, content(TEMPLATES / name))
            zip_release(staging, target / 'cef_cloud_full.zip', code_only=False)
        zip_release(staging, target / 'cef_code_update.zip', code_only=True)


if __name__ == '__main__':
    main()
