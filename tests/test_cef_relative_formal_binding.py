"""Formal original64+dynamic64 binding uses original matrices and actual scope."""
import json
from pathlib import Path
import numpy as np
import pytest
from cef.data import receipt,bind_supplement
from cef.relative_baseline import PROTOCOL


@pytest.mark.parametrize('cover',[True,False])
def test_formal_relative_manifest_checks_actual_64_case_scope(tmp_path,cover):
    root=Path(__file__).resolve().parents[1]
    original=json.loads((root/'data/cef_v1_3_20261026/tsp_manifest.json').read_text())
    original['train']=original['train'][:64]
    source=tmp_path/'generator.py';source.write_text('def generate(n_cities,seed,parameters): pass\n')
    params=tmp_path/'parameters.json';params.write_text('{}')
    rows=[]
    for i in range(64):
        n=(500 if i==62 else 1000 if i==63 else 100) if cover else 100
        xy=np.random.default_rng(7300+i).random((n,2))
        matrix=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
        path=tmp_path/f'case{i}.npz';np.savez(path,coordinates=xy,distance_matrix=matrix)
        rows.append(dict(id=f'supplement_{i:04d}',split='train',training_group='supplement',
            n_cities=n,generator_seed=7300+i,source=dict(generator=receipt(source),parameters=receipt(params)),**receipt(path)))
    path=tmp_path/'supplement.json'
    path.write_text(json.dumps(dict(protocol=PROTOCOL,diagnostic=False,train=rows)))
    if cover:
        result=bind_supplement(original,path)
        assert len(result['train'])==128
        assert result['train'][:64]==original['train']
        assert all('reference_record' not in r for r in result['train'][64:])
    else:
        with pytest.raises(ValueError,match='coverage'):
            bind_supplement(original,path)
