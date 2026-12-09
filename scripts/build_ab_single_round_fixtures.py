"""Seal the completed cloud calibration rows and three original cold boards."""

import argparse
from base64 import b85encode
import json
import math
from pathlib import Path
import sys
import textwrap
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cef.eval_calib_fixtures import load_fixtures
from cef.fce_measurements import coordinate_hash
from cef.run_eval_calibration import validate_fixtures
from cef.store import Archive, canonical, digest
from cef.task_tools import _atomic


PARENT = '26_R2_4d37641b'
BASE = 'Frozen_Seed'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def calibration_fixture(directory, fixtures):
    report = load(directory / 'calibration_report.json')
    protocol = load(directory / 'freeze.json')
    if (protocol != report['protocol'] or protocol['version'] != 1 or protocol['seconds'] != 60.0
            or protocol['workers'] != 16 or protocol['external_seed'] != 2025
            or protocol['fixtures_sha256'] != digest(canonical(fixtures))):
        raise ValueError('cloud calibration input binding mismatch')
    panel = report['synthetic']
    cases = fixtures['cases']
    if panel['cases'] != {c: {k: v for k, v in r.items() if k != 'coordinates'} for c, r in cases.items()}:
        raise ValueError('calibration case metadata does not match coordinate hashes')
    by_case = dict.fromkeys(cases, math.inf)
    receipts = {}
    for label, source in fixtures['sources'].items():
        rows = panel['continuous'][label]
        if rows.keys() != cases.keys():
            raise ValueError(f'incomplete calibration ledger for {label}')
        reused = set(panel['reused_continuous'][label])
        for cid, objective in rows.items():
            if cid in reused:
                if objective != fixtures['cache'][label][cid]:
                    raise ValueError(f'historical calibration receipt mismatch: {label}/{cid}')
            else:
                row = load(directory / 'continuous' / label / (cid + '.json'))
                if not row['valid'] or row['seed'] != cases[cid]['seed'] or row['objective'] != objective:
                    raise ValueError(f'new calibration receipt mismatch: {label}/{cid}')
            if not math.isfinite(objective) or objective <= 0:
                raise ValueError(f'invalid calibration objective: {label}/{cid}')
            if label != BASE:
                by_case[cid] = min(by_case[cid], objective)
        if label in (PARENT, BASE):
            receipts[label] = dict(source_id=source['sha256'], values=rows,
                                   historical_reused=len(reused), measured=len(cases) - len(reused))
    if (report['gold_truth'][PARENT]['source_sha256'] != fixtures['sources'][PARENT]['sha256']
            or report['gold_truth'][PARENT]['cases'] != fixtures['truth'][PARENT]['cases']):
        raise ValueError('external parent reference mismatch')
    return dict(protocol=protocol, measurements=receipts, pool_reference=by_case)


def cold_fixtures(directory, fixtures):
    output = {}
    seed_id = fixtures['sources'][BASE]['sha256']
    for seed in (2025, 2026, 2027):
        run = next(directory.glob(f's{seed}_*'))
        events = Archive(run / 'training', read_only=True)
        profile = load(run / 'fce_manifest.json')['profile']
        cold = events.of('round')[0]
        board = cold['board']
        if (cold['round'] != 0 or cold['champion'] != seed_id or len(set(board)) != 64
                or digest(events.read_source(seed_id)) != seed_id or profile['seed'] != seed or profile['seconds'] != 60):
            raise ValueError(f'cold board identity mismatch: {run.name}')
        cases = {r['id']: r for r in events.of('synthetic_case')}
        ledger = Archive(run / 'measurements', read_only=True)
        measured = {r['case']: r['record'] for r in ledger.of('measurement')
                    if r['source'] == seed_id and r['seconds'] == 60 and r['seed'] == seed}
        packed, scores = {}, {}
        for cid in board:
            row = cases[cid]
            points = np.load(run / 'coordinates' / (cid + '.npy'), allow_pickle=False)
            geometry = coordinate_hash(points[np.lexsort((points[:, 1], points[:, 0]))])
            result = measured[cid]
            if (coordinate_hash(points) != cid or row['geometry'] != geometry or points.shape != (row['n'], 2)
                    or not result['valid'] or result['seed'] != seed or not math.isfinite(result['objective'])
                    or result['objective'] <= 0):
                raise ValueError(f'cold case or receipt mismatch: {cid}')
            packed[cid] = dict(row, generator_seed=row['seed'], seed=seed,
                               coordinates=b85encode(zlib.compress(np.ascontiguousarray(points, dtype='<f8'))).decode())
            scores[cid] = {k: result.get(k) for k in ('valid', 'objective', 'solver_elapsed',
                                                       'progress', 'seed', 'self_regret', 'error')}
        output[str(seed)] = dict(run=run.name, board=board, cases=packed, parent_scores=scores)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT / 'cef' / 'ab_single_round_fixtures.py')
    args = parser.parse_args()
    fixtures = load_fixtures()
    validate_fixtures(fixtures)
    verified = dict(calibration=calibration_fixture(args.calibration, fixtures),
                    cold=cold_fixtures(args.history, fixtures))
    payload = canonical(verified)
    packed = b85encode(zlib.compress(payload.encode(), level=9)).decode()
    source = ('"""Sealed cloud calibration measurements and cold-start boards."""\n'
              'from base64 import b85decode\nfrom functools import lru_cache\n'
              'import json\nimport zlib\n\n'
              f'PAYLOAD_SHA256 = {digest(payload)!r}\n_DATA = (\n' +
              '\n'.join('    ' + repr(s) for s in textwrap.wrap(packed, 100, break_on_hyphens=False)) +
              '\n)\n\n\n@lru_cache(maxsize=1)\ndef load_ab_fixtures():\n'
              '    return json.loads(zlib.decompress(b85decode(_DATA)))\n')
    _atomic(args.out, source)
    print(f'{args.out} | 48 paired calibration cases + 3x64 cold cases')


if __name__ == '__main__':
    main()
