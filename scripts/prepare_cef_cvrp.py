"""Acquire fresh public EoH-S development and its 135 named CVRPLIB tests."""
import hashlib
import io
import json
import pickle
import re
import ssl
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from cef.cvrp_data import save_row, validate_instance, route_objective
from cef.task_tools import _atomic
from cef.store import canonical
from cef.data import receipt

DEST=ROOT/'data/cvrp_eohs256'
BASE='https://raw.githubusercontent.com/FeiLiu36/EoH-S/main/'
TRAIN_URL=BASE+'examples/training/cvrp_set/data_cvrp_10_150_256_withbaseline.pkl'
PAPER='https://arxiv.org/html/2508.03082'
MIRROR='https://raw.githubusercontent.com/inria-UFF/VRPSolverEasy/master/VRPSolverEasy/demos/data/CVRP/'
X_SOL='https://raw.githubusercontent.com/PyVRP/Instances/main/CVRP/'


def acquire(url,path):
    path=Path(path)
    if not path.exists():
        request=urllib.request.Request(url,headers={'User-Agent':'CEF CVRP reproducible data preparation'})
        with urllib.request.urlopen(request,context=ssl.create_default_context(cafile=certifi.where()),timeout=90) as r:
            data=r.read()
        _atomic(path,data)
    return path.read_bytes()


class NumpyOnly(pickle.Unpickler):
    def find_class(self,module,name):
        allowed={('numpy','ndarray'),('numpy','dtype')}
        allowed|={(m,n) for m in ('numpy.core.multiarray','numpy._core.multiarray') for n in ('scalar','_reconstruct')}
        if (module,name) not in allowed:raise pickle.UnpicklingError('disallowed serialized type '+module+'.'+name)
        return super().find_class(module,name)


def prepare(root=DEST):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    raw=root/'public_source';raw.mkdir(exist_ok=True)
    pkl=raw/'eohs_training.pkl';data=NumpyOnly(io.BytesIO(acquire(TRAIN_URL,pkl))).load()
    if len(data)!=256:raise ValueError('official development count changed')
    train=[]
    for i,(xy,matrix,demand,capacity,baseline) in enumerate(data):
        demand=np.asarray(demand,dtype=int).tolist();demand[0]=0
        instance=validate_instance(dict(coordinates=np.asarray(xy).tolist(), distance_matrix=np.asarray(matrix).tolist(),
                                       demands=demand,capacity=int(capacity)))
        train.append(save_row(root/'train',f'eohs_{i:04d}',instance,group='original',reference=float(baseline),
            reference_kind='EoH-S_author_supplied_LKH_cost_not_recertified',source=dict(url=TRAIN_URL,**receipt(pkl))))
    html=acquire(PAPER,raw/'eohs_paper.html').decode()
    names=sorted(set(re.findall(r'\b([ABEFMPX]-n\d+-k\d+)\b',html)))
    if len(names)!=135:raise ValueError('EoH-S CVRPLIB list changed; inspect before continuing')

    def one(name):
        import vrplib
        instance_url=(X_SOL if name.startswith('X-') else MIRROR)+name+'.vrp'
        path=raw/(name+'.vrp');text=acquire(instance_url,path).decode()
        parsed=vrplib.read_instance(path,compute_edge_weights=False)
        if parsed.get('edge_weight_type')!='EUC_2D' or parsed.get('distance') is not None:
            raise ValueError('unsupported external CVRP distance contract: '+name)
        xy=np.asarray(parsed['node_coord'],dtype=float)
        demand=np.asarray(parsed['demand'],dtype=int).tolist()
        if list(parsed['depot'])!=[0]:raise ValueError('benchmark depot must be index 0')
        matrix=np.floor(np.linalg.norm(xy[:,None]-xy[None,:],axis=2)+.5)
        instance=validate_instance(dict(coordinates=xy.tolist(),distance_matrix=matrix.tolist(),demands=demand,capacity=int(parsed['capacity'])))
        if name.startswith('X-'):
            solpath=raw/(name+'.sol');sol=acquire(X_SOL+name+'.sol',solpath).decode()
            routes=[[int(v) for v in line.split(':',1)[1].split()] for line in sol.splitlines() if line.lower().startswith('route')]
            declared=float(re.search(r'Cost\s+([0-9.]+)',sol,re.I)[1]);actual=route_objective(instance,routes)
            if declared!=actual:raise ValueError('published witness cost mismatch: '+name)
            reference=declared;kind='published_feasible_solution_cost';ref_source=dict(url=X_SOL+name+'.sol',**receipt(solpath))
        else:
            match=re.search(r'(?:Optimal|Best(?: known)?)\s*(?:value|cost)?\s*[:=]\s*([0-9.]+)',text,re.I)
            if match:
                reference=float(match[1]);kind='published_instance_header_reference_not_recertified';ref_source=receipt(path)
            else:
                catalog=ROOT/'configs/cvrp_published_references.json'
                published=json.loads(catalog.read_text(encoding='utf-8'))
                if name not in published['references']:raise ValueError('published benchmark cost missing: '+name)
                reference=published['references'][name];kind='published_CVRPLIB_catalog_reference';ref_source=dict(url=published['source'],**receipt(catalog))
        row=save_row(root/'test',name,instance,group='external',reference=reference,reference_kind=kind,
                     source=dict(url=instance_url,**receipt(path)),reference_source=ref_source,
                     evaluation_metric='cvrplib_original_distance_v1',distance_rule='EUC_2D floor(d+0.5)',benchmark_set=name[0])
        row['split']='test'
        return row

    test=[]
    with ThreadPoolExecutor(4) as pool:
        for row in pool.map(one,names):
            test.append(row)
            if len(test)%16==0 or len(test)==len(names):print(f'Prepare CVRPLIB | {len(test)}/{len(names)}',flush=True)
    from cef.tasks import TaskAdapter
    adapter=TaskAdapter('cvrp')
    train_keys={canonical(adapter.solver_input(adapter.load(r))) for r in train}
    if any(canonical(adapter.solver_input(adapter.load(r))) in train_keys for r in test):raise ValueError('development/test overlap')
    manifest=dict(task='cvrp',train=train,test=test,original_count=256,
        origin='Fresh public official EoH-S development artifact and independent author-maintained CVRPLIB mirrors',
        metric='cvrplib_original_distance_v1',distance_rule='Original continuous development matrices; original EUC_2D integer external matrices',
        comparability='External list matches EoH-S, but original integer metric/BKS differ from paper normalized-coordinate LKH scoring; published gap table is not a matched direct baseline.',
        test_list_source=receipt(raw/'eohs_paper.html'))
    _atomic(root/'manifest.json',canonical(manifest))
    print('CVRP data: '+str(root/'manifest.json'))
    return manifest


if __name__=='__main__':prepare()
