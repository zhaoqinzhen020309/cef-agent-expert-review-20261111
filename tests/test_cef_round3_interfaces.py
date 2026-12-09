import copy
import json
from pathlib import Path

import pytest

from cef.task_tools import TaskTools
from cef.task_worker import capability_manifest
from cef.workflow_tools import enable_workflow_tools
from test_cef_workflow_tools import algorithm_fixture
from cef.tool_agents import run_algorithm_task
from test_cef_tool_agents import NativeFake


def test_analysis_modules_typename_and_recursive_numpy(tmp_path):
    tools = TaskTools(tmp_path, {}, lambda p: {'accepted': False})
    out = tools.dispatch('run_python', dict(code="import re, statistics, difflib, hashlib\nimport numpy as np\nresult={'match':bool(re.search('a','cat')),'mean':statistics.mean([1,3]),'diff':list(difflib.ndiff(['a'],['b'])),'hash':hashlib.sha256(b'x').hexdigest(),'kind':typename({'a':1}),'nested':[np.bool_(True), {'x':np.array([False,True]),'y':np.int64(3)}]}", input_artifact_ids=[]))
    assert out['ok'], out
    assert out['result']['nested'] == [True, {'x':[False,True], 'y':3}]
    assert out['result']['kind'] == 'dict'
    assert 'typename' in capability_manifest()['injected_globals']


def test_import_and_type_errors_are_actionable_but_real_errors_stay_failed(tmp_path):
    tools = TaskTools(tmp_path, {}, lambda p: {'accepted': False})
    for code, expected in [('import pathlib', 'pathlib'), ('result=type(1).__name__', 'typename'), ('result=[][2]', 'IndexError')]:
        out=tools.dispatch('run_python', dict(code=code,input_artifact_ids=[]))
        assert not out['ok']
        assert expected in out['error'], out


def test_rejected_complete_package_and_checks_survive_then_same_source_submits(tmp_path):
    engine, package, source_id = algorithm_fixture(tmp_path)
    engine.config['agent_tool_loop_v1'] = True
    bad=copy.deepcopy(package)
    bad['evidence_ids']=['not-real-evidence']
    model=NativeFake([
        ('submit_solver_candidate',dict(parent_id='warm_start',source_id=source_id,package=bad)),
        ('submit_solver_candidate',dict(parent_id='warm_start',source_id=source_id,package=package)),
    ])
    decision=run_algorithm_task(engine,model,'planner',engine.state(),'retry:planner')
    rejection=json.loads(model.messages[1][-1]['content'])
    assert not rejection['accepted']
    assert rejection['validation_errors'][0]['field']=='package.evidence_ids[0]'
    assert rejection['validation_errors'][0]['value']=='not-real-evidence'
    raw=json.loads(Path(rejection['receipt']['frozen_path']).read_text(encoding='utf-8'))
    assert raw==dict(parent_id='warm_start',source_id=source_id,package=bad)
    checks=json.loads(Path(rejection['validation_receipt']['frozen_path']).read_text(encoding='utf-8'))
    assert checks['accepted'] is False and checks['validation_errors']==rejection['validation_errors']
    assert decision['candidate_source_id']==source_id and decision['prepared_package']==package


def test_read_shape_describes_parsed_inputs(tmp_path):
    tools=TaskTools(tmp_path, {'x.json':dict(type='json',value={'rows':[1]})},lambda p:dict(accepted=False))
    out=tools.dispatch('read_artifact',dict(artifact_id='x.json'))
    assert out['value_shape']==dict(type='object',fields={'rows':'list'})


def test_pressure_compaction_preserves_candidate_and_current_validation_issue(tmp_path):
    from cef.tool_session import ToolSession
    model=NativeFake([])
    session=ToolSession(tmp_path/'session',model,[],lambda **args:None,role='planner',system='goal',payload={},
        runtime_v2=True,context_window_tokens=100,context_storage=lambda text:'execution:original.json')
    issue=dict(ok=False,error='wrong evidence',validation_errors=[dict(field='package.evidence_ids[0]',value='bad')],
               receipt={'artifact_id':'execution:attempt'},candidate_source_id='source:'+'a'*64,noise='x'*3000)
    session.messages=[dict(role='tool',tool_call_id='old',content=json.dumps(issue))]
    session._manage_context({'usage':{'prompt_tokens':101}},1,0,set())
    compact=json.loads(session.messages[0]['content'])
    assert compact['receipt']==issue['receipt']
    assert compact['validation_errors']==issue['validation_errors']
    assert compact['candidate_source_id']==issue['candidate_source_id']
    assert compact['artifact_id']=='execution:original.json'


def test_relative_training_inspection_labels_actual_metric_and_denominator():
    from cef.workflow_tools import inspect_cases
    materials={k:dict(type='json',value=v) for k,v in {
        'training_cases.json':[dict(id='one',instance={'distance_matrix':[[0,1],[1,0]]},training_baseline={'objective':2.1})],
        'training_records.json':[dict(instance_id='one',candidate_id='p',valid=True,fitness=-2.,objective=2.058,elapsed=.15)],
        'evaluation_contract.json':dict(fitness_metric={'name':'mean_relative_length_to_fixed_baseline_pct','unit':'percent'})}.items()}
    out=inspect_cases(materials)
    assert out['cases'][0]['training_baseline']=={'objective':2.1}
    obs=out['cases'][0]['observations'][0]
    assert obs['relative_length_pct']==-2. and 'gap_pct' not in obs
    assert obs['elapsed_s']==.15
    assert out['fitness_metric']['name']=='mean_relative_length_to_fixed_baseline_pct'


def test_relative_data_submit_checks_dispatched_scale_coverage_and_summary(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import patch
    from test_cef_exploration_efficiency import enabled_fixture,data_payload
    from cef.tool_agents import run_data_task
    from cef.tasks import TaskAdapter
    engine,tools,proposal,context=enabled_fixture(tmp_path)
    engine.config['training_protocol']='relative_baseline_dynamic_v1'
    engine.adapter=TaskAdapter('tsp','relative_baseline_dynamic_v1')
    payload=data_payload(engine,context)
    payload.update(target_city_counts=[100,500,1000],training_protocol='relative_baseline_dynamic_v1')
    proposal['rules'][0]['n_cities']=100
    path=tmp_path/'candidate.json';path.write_text(json.dumps(proposal),encoding='utf-8')
    def inspect(engine,model,role,payload,root,artifacts,submit,summary,*args,**kwargs):
        with pytest.raises(ValueError,match='coverage'):
            submit(path,SimpleNamespace(resolve_data_proposal=lambda value:value))
        assert summary['training_city_counts']==[100,500,1000]
        assert summary['fitness_metric']['name']=='mean_relative_length_to_fixed_baseline_pct'
        assert summary['city_count_policy']['required_dispatched_sizes']==[100,500,1000]
        return {'checked':True}
    with patch('cef.tool_agents._run',side_effect=inspect),patch('cef.tool_agents.generate_coordinates',side_effect=AssertionError('coverage must be checked before generation')):
        assert run_data_task(engine,None,payload,context['root'],context['settings'])=={'checked':True}
