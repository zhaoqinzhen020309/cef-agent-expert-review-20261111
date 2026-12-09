"""City count travels through real generation, preparation and formal audits."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cef.data import audit_supplement, audit_training, receipt, SUPPLEMENT_PROTOCOL
from cef.instance_design import validate_design_config, design_seeds
from cef.integrated_data import candidate_preparation, IntegratedDataProvider
from cef.recipes import normalize_rules, dispatch
from cef.store import canonical

LINE = '''import random
def generate(n_cities, seed, parameters):
    rng = random.Random(seed)
    span = 0.4 + 0.4 * rng.random()
    return [[span * i / (n_cities - 1), 0.0] for i in range(n_cities)]
'''


def rule(n=None):
    result=dict(name='line',source=LINE,parameters={},weight=1)
    if n is not None:result['n_cities']=n
    return result


def settings():
    return dict(iterations=1,instances=64,n_cities=200,workers=1,solver_seconds=60,
                generator_seconds=5,reference_seconds=10,reference_gap_pct=.00001,
                data_seed=2025,solver_seed=2025,agent_tool_loop_v1=True)


def test_formal_non100_config_is_accepted_without_diagnostic_bypass():
    assert len(validate_design_config(settings()))==64


def test_mixed_rule_city_counts_are_deterministic_and_bound_to_identity():
    rules=normalize_rules(dict(rules=[rule(200),rule(500)]))
    assert len({r['version'] for r in rules})==2
    plan=dispatch(rules,design_seeds(2025,64))
    assert {r['n_cities'] for r in plan}=={200,500}
    assert plan==dispatch(rules,design_seeds(2025,64))
    for item in plan:
        assert item['n_cities']==next(r['n_cities'] for r in rules if r['version']==item['rule_version'])


@pytest.mark.parametrize('size',[True,2,0,-1,200.5,'200',None])
def test_explicit_invalid_rule_city_count_is_not_silently_ignored(size):
    proposal=rule();proposal['n_cities']=size
    with pytest.raises(ValueError,match='n_cities'):
        normalize_rules(dict(rules=[proposal]))


def test_legacy_rule_hash_and_dispatch_stay_identical():
    r=normalize_rules(dict(rules=[rule()]))[0]
    expected=hashlib.sha256(canonical(dict(source=LINE,parameters={})).encode()).hexdigest()
    assert r['version']==expected
    assert 'n_cities' not in r
    assert all('n_cities' not in item for item in dispatch([r],[11,12]))


def test_preparation_uses_rule_size_and_never_reuses_other_size(tmp_path):
    # Analytical line-tour reference isolates size transport, not SCIP quality.
    def reference(matrix,*args):
        n=len(matrix);tour=list(range(n))
        length=sum(matrix[tour[i],tour[(i+1)%n]] for i in range(n))
        return dict(solution=tour,objective=float(length),lower_bound=float(length),
                    bound_gap_pct=0,reference_kind='HiGHS_numerically_bounded_tour')
    c=settings();c['n_cities']=100
    provider=IntegratedDataProvider(c,None)
    roots=[]
    with patch('cef.integrated_data.independent_reference',side_effect=reference) as solve:
        for n in [200,500]:
            rules,plan,folder=candidate_preparation(tmp_path,dict(rules=[rule(n)]),[123],c)
            roots.append(folder)
            row=provider.prepare_case(folder,plan[0],rules[0],c)
            with np.load(row['path']) as z:
                assert z['coordinates'].shape==(n,2)
                assert z['distance_matrix'].shape==(n,n)
            assert row['n_cities']==n
            from cef.integrated_data import rules_from_manifest
            assert rules_from_manifest(dict(train=[row]))[0]['n_cities']==n
            assert provider.prepare_case(folder,plan[0],rules[0],c)==row
        assert solve.call_count==2
    assert roots[0]!=roots[1]


def test_formal_original64_plus_mixed_supplement64_audit(tmp_path):
    gen=tmp_path/'generator.py';gen.write_text(LINE)
    params=tmp_path/'parameters.json';params.write_text('{}')
    rows=[]
    for i in range(64):
        n=200 if i%2==0 else 300
        span=.4+i/256
        xy=np.column_stack([np.linspace(0,span,n),np.zeros(n)])
        matrix=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
        tour=list(range(n));length=float(sum(matrix[tour[j],tour[(j+1)%n]] for j in range(n)))
        path=tmp_path/f'{i}.npz';np.savez(path,coordinates=xy,distance_matrix=matrix)
        ref=tmp_path/f'{i}.json'
        ref.write_text(json.dumps(dict(solution=tour,objective=length,lower_bound=length,bound_gap_pct=0)))
        rows.append(dict(id=f'supplement_{i:04d}',split='train',training_group='supplement',n_cities=n,
            **receipt(path),reference=length,reference_kind='HiGHS_numerically_bounded_tour',
            reference_record=receipt(ref),generator_seed=i,reference_gap_tolerance_pct=.00001,
            source=dict(generator=receipt(gen),parameters=receipt(params))))
    audit_supplement(rows)
    root=Path(__file__).resolve().parents[1]
    original=json.loads((root/'data/cef_v1_3_20261026/tsp_manifest.json').read_text())['train']
    assert audit_training('tsp',original+rows,SUPPLEMENT_PROTOCOL)['valid']
    rows[0]['n_cities']=201
    with pytest.raises(ValueError):audit_supplement(rows)


def test_research_probe_can_exceed_existing_training_size(tmp_path):
    from test_cef_measured_loop import fixture
    from cef.task_experiments import TaskExperiments
    engine,tools,_,context=fixture(tmp_path)
    source=Path(engine.config['warm_start_source']).read_text()
    tools.artifacts['training_cases.json']={'type':'json','value':[
        dict(id='train_0',instance=dict(distance_matrix=[[abs(i-j) for j in range(100)] for i in range(100)]),seed=2025,reference=198)]}
    tools.artifacts['solver.py']={'type':'text','value':source}
    tools.artifacts['generator.py']={'type':'text','value':LINE}
    # Actual generation, actual restricted worker, no reference or API request.
    result=TaskExperiments(engine,tools).run('solver.py',generator_id='generator.py',
        seeds=[42],n_cities=200,time_limit_s=engine.runner.limit,trace=False)
    assert result['cases'][0]['valid'],result
    evidence=json.loads((tools.results/result['artifact_id'].split(':',1)[1]).read_text())
    from cef.instance_refs import load_instance
    assert len(load_instance(evidence['input_cases'][0]['instance'])['distance_matrix'])==200
    assert result['cases'][0]['reference_gap_pct'] is None


def test_data_probe_and_formal_preparation_use_identical_non100_case(tmp_path):
    from test_cef_measured_loop import fixture
    from cef.task_experiments import TaskExperiments
    engine,tools,_,context=fixture(tmp_path)
    proposal=dict(rules=[rule(200)])
    tools._write('candidate.json',json.dumps(proposal))
    def reference(matrix,*args):
        n=len(matrix);tour=list(range(n))
        length=float(sum(matrix[tour[i],tour[(i+1)%n]] for i in range(n)))
        return dict(solution=tour,objective=length,lower_bound=length,bound_gap_pct=0,
                    reference_kind='HiGHS_numerically_bounded_tour')
    with patch('cef.integrated_data.independent_reference',side_effect=reference) as solver:
        measured=TaskExperiments(engine,tools,data_context=context).measure_data_candidate('candidate.json',[0])
        assert measured['ok'],measured
        rules,plan,folder=candidate_preparation(context['root'],proposal,context['payload']['instance_seeds'],context['settings'])
        row=IntegratedDataProvider(context['settings'],None).prepare_case(folder,plan[0],rules[0],context['settings'])
        assert row['n_cities']==200
        assert solver.call_count==1
        assert measured['cases'][0]['n_cities']==200
        assert measured['cases'][0]['reference']==row['reference']
