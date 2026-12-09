"""Retain first attempts; retry unfinished checks with independent feasible starts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import sys
import numpy as np
from validate_scip_tsplib29 import ROOT, evaluate, write
from cef.reference_scip_solver import matrix_identity


def feasible_start(matrix):
    # Only distances are inputs. Known reference costs/tours are never consulted.
    n=len(matrix); best=None; best_cost=float('inf')
    for first in range(n):
        unused=np.ones(n,dtype=bool);unused[first]=False;tour=[first]
        while unused.any():
            costs=np.where(unused,matrix[tour[-1]],np.inf)
            following=int(np.argmin(costs));tour.append(following);unused[following]=False
        cost=sum(matrix[tour[i],tour[(i+1)%n]] for i in range(n))
        if cost<best_cost:best_cost=cost;best=tour
    tour=np.asarray(best)
    while True:
        following=np.roll(tour,-1)
        delta=matrix[tour[:,None],tour[None,:]]+matrix[following[:,None],following[None,:]]-matrix[tour,following][:,None]-matrix[tour,following][None,:]
        valid=np.triu(np.ones((n,n),dtype=bool),2);valid[0,-1]=False
        delta=np.where(valid,delta,np.inf)
        i,j=np.unravel_index(np.argmin(delta),delta.shape)
        if delta[i,j]>=-1e-10:break
        tour[i+1:j+1]=tour[i+1:j+1][::-1]
    return tour.tolist()


def main():
    folder=Path(sys.argv[1]);seconds=float(sys.argv[2]) if len(sys.argv)>2 else 300
    records=[json.loads(line) for line in (folder/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=json.loads((ROOT/'data/tsplib_unrounded_original_reference_v1/tsp_manifest.json').read_text(encoding='utf-8'))['test']
    pending=[r for r in records if not r['accepted_reference']]
    retry=folder/'retry_with_independent_feasible_start';retry.mkdir(exist_ok=False)
    write(retry/'protocol.json',dict(seconds=seconds,starting_tour='best all-start nearest-neighbor, then converged best-improvement 2-opt; distances only; no known answer used',
          pending=[dict(id=r['id'],mode=r['mode']) for r in pending],purpose='Verify same SCIP model/certifier; retain all first-attempt failures.'))
    def work(record):
        row=next(r for r in rows if r['id']==record['id']);mode=record['mode']
        binding=row['source']['original_matrix'] if mode=='original' else row
        with np.load(binding['path'],allow_pickle=False) as z:matrix=z['distance_matrix']
        old=json.loads((folder/mode/row['id']/'state.json').read_text(encoding='utf-8'))
        destination=retry/mode/row['id'];destination.mkdir(parents=True)
        write(destination/'state.json',dict(matrix_hash=matrix_identity(matrix),cuts=old['cuts'],tour=feasible_start(matrix)))
        return evaluate(row,mode,retry,seconds)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for r in pool.map(work,pending):
            with (retry/'results.jsonl').open('a',encoding='utf-8',newline='\n') as stream:stream.write(json.dumps(r)+'\n')
            print(json.dumps(r),flush=True)
            records=[x for x in records if (x['mode'],x['id'])!=(r['mode'],r['id'])]+[r]
    write(folder/'combined_summary.json',dict(records=records,counts={mode:dict(attempted=sum(r['mode']==mode for r in records),
          accepted=sum(r['mode']==mode and r['accepted_reference'] for r in records),
          matches=sum(r['mode']==mode and r['matches_original_reference'] is True for r in records)) for mode in ('original','unrounded')}))
    with (folder/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        keys=['id','mode','original_reference','objective','matches_original_reference','accepted_reference','bound_gap_pct','solver_seconds','error']
        writer=csv.DictWriter(stream,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(sorted(records,key=lambda r:(r['mode'],r['cities'],r['id'])))


if __name__=='__main__':main()
