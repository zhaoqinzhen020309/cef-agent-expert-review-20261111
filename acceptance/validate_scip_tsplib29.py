"""Independent TSPLIB29 reference-backend check; never changes research scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cef.reference_windows import certify, backend_manifest
from cef.tasks import TaskAdapter


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8', newline='\n')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(row, mode, folder, seconds):
    directory = folder / mode / row['id']
    directory.mkdir(parents=True, exist_ok=True)
    binding = row['source']['original_matrix'] if mode == 'original' else row
    if digest(binding['path']) != binding['sha256']:
        raise ValueError('input hash changed: ' + row['id'])
    with np.load(binding['path'], allow_pickle=False) as archive:
        matrix = np.asarray(archive['distance_matrix'], dtype=float)
    request = dict(matrix=matrix.tolist(), seconds=seconds, gap_pct=.00001, checkpoint=str(directory/'state.json'))
    write(directory/'request.json', request)
    env = {k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('KEY','TOKEN','SECRET','PASSWORD','PROXY'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    start = time.monotonic()
    record = dict(id=row['id'], mode=mode, cities=len(matrix), original_reference=row['reference'],
                  source_sha256=binding['sha256'], accepted_reference=False, objective=None,
                  lower_bound=None, bound_gap_pct=None, matches_original_reference=None, error=None)
    try:
        with (directory/'stdout.log').open('wb') as out, (directory/'stderr.log').open('wb') as err:
            process = subprocess.run([sys.executable,'-I','-u',str(ROOT/'cef/reference_windows_worker.py'),
                                      str(directory/'request.json'),str(directory/'raw.json')],
                                     stdout=out,stderr=err,env=env,timeout=seconds+30)
        raw = json.loads((directory/'raw.json').read_text(encoding='utf-8'))
        if process.returncode or raw.get('error'):
            raise RuntimeError(raw.get('error', 'worker exit '+str(process.returncode)))
        record['solver_status'] = raw['status']
        record['solver_seconds'] = raw['seconds']
        tour = raw.get('solution')
        if tour is not None:
            record['objective'] = TaskAdapter('tsp').objective(dict(distance_matrix=matrix.tolist()),tour)
            record['difference_from_original_reference'] = record['objective'] - row['reference']
            if mode == 'original':
                record['matches_original_reference'] = abs(record['difference_from_original_reference']) < 1e-7
        checked = certify(matrix,raw,.00001)
        record.update(accepted_reference=True,objective=checked['objective'],lower_bound=checked['lower_bound'],
                      bound_gap_pct=checked['bound_gap_pct'],reference_kind=checked['reference_kind'])
        write(directory/'certified.json', checked)
    except Exception as error:
        record['error'] = type(error).__name__ + ': ' + str(error)
    record['wall_seconds'] = time.monotonic()-start
    write(directory/'result.json',record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=120)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--modes',nargs='+',default=['original','unrounded'],choices=['original','unrounded'])
    args=parser.parse_args()
    manifest=ROOT/'data/tsplib_unrounded_original_reference_v1/tsp_manifest.json'
    rows=json.loads(manifest.read_text(encoding='utf-8'))['test']
    assert len(rows)==29
    folder=ROOT/'acceptance'/('scip_tsplib29_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir()
    write(folder/'freeze.json',dict(manifest_sha256=digest(manifest),backend=backend_manifest(),
          script_sha256=digest(__file__),settings=vars(args),instances=rows,
          purpose='Backend validation only. Integer original distances compared to frozen references; unrounded is a different objective. No LLM, no training selection changes.'))
    print('Output:',folder,flush=True)
    records=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs={pool.submit(evaluate,row,mode,folder,args.seconds):(mode,row['id']) for mode in args.modes for row in rows}
        for future in as_completed(jobs):
            record=future.result();records.append(record)
            with (folder/'results.jsonl').open('a',encoding='utf-8',newline='\n') as stream:
                stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            print(f"{len(records)}/{len(jobs)} | {record['mode']} {record['id']} | accepted={record['accepted_reference']} | match={record['matches_original_reference']} | objective={record['objective']} | {record['error'] or ''}",flush=True)
    write(folder/'summary.json',dict(records=records,counts={mode:dict(attempted=sum(r['mode']==mode for r in records),
          accepted=sum(r['mode']==mode and r['accepted_reference'] for r in records),
          matches=sum(r['mode']==mode and r['matches_original_reference'] is True for r in records)) for mode in args.modes}))


if __name__=='__main__':
    main()
