import json
from pathlib import Path

import pytest


def test_upgrade_requires_a_completed_boundary_not_a_partial_task():
    from cef.workflow_upgrade import completed_boundary
    complete=[dict(kind='round_complete',data={'round':1}),
              dict(kind='manual_step_requested',data={'target_round':2}),
              dict(kind='round_complete',data={'round':2})]
    assert completed_boundary(complete)==2
    with pytest.raises(ValueError,match='pending'):
        completed_boundary(complete+[dict(kind='manual_step_requested',data={'target_round':3})])
    with pytest.raises(ValueError):completed_boundary([])
    with pytest.raises(ValueError,match='finished'):
        completed_boundary(complete+[dict(kind='manual_finished',data={})])


def test_upgrade_forks_without_touching_original_and_preserves_round_history(tmp_path,monkeypatch):
    from cef import workflow_upgrade
    from cef.data import receipt
    from cef.store import canonical
    from test_cef_integrated import small_fixture
    (tmp_path/'inputs').mkdir()
    config,_=small_fixture(tmp_path/'inputs',rounds=1)
    project=workflow_upgrade.PROJECT
    runtime=project/'cef/task_tools.py'
    source=tmp_path/'original';(source/'search/runtime_snapshot/cef').mkdir(parents=True)
    frozen=source/'search/runtime_snapshot/cef/task_tools.py';frozen.write_text('# original runtime\n')
    config.update(run_dir=str(source/'search'),manual_rounds=True,max_iterations=None,
                  agent_tool_loop_v1=True,agent_task_runtime_v2=True,measured_research_loop_v1=True,
                  exploration_efficiency_v1=True,tool_context_window_tokens=1000000)
    config['implementation_source_manifest']=[dict(path=str(runtime),sha256=receipt(frozen)['sha256'])]
    history=[dict(kind='manifest',data=config),dict(kind='round_complete',data={'round':1})]
    (source/'search_config.json').write_text(canonical(config),encoding='utf-8')
    journal=source/'search/facts.jsonl';journal.write_text(''.join(canonical(e)+'\n' for e in history),encoding='utf-8')
    original=journal.read_bytes()
    # This fixture tests branch mechanics; full production validation is run
    # separately against the real frozen experiment, not this minimal config.
    monkeypatch.setattr(workflow_upgrade,'validate',lambda c,**kw:c)
    dest=tmp_path/'upgraded'
    (source/'search/owner.lock').write_text('active')
    with pytest.raises(ValueError,match='owner'):workflow_upgrade.upgrade_run(source,dest)
    (source/'search/owner.lock').unlink()
    output=workflow_upgrade.upgrade_run(source,dest)
    assert output==dest and journal.read_bytes()==original
    new=json.loads((dest/'search_config.json').read_text())
    assert new['research_workflow_tools_v1'] and new['run_dir']==str(dest/'search')
    copied=[json.loads(l) for l in (dest/'search/facts.jsonl').read_text().splitlines()]
    assert copied[1]==history[1]
    assert (dest/'search/runtime_snapshot/cef/task_tools.py').read_bytes()==runtime.read_bytes()
    assert (dest/'workflow_upgrade.json').exists()
    assert not (dest/'workflow_upgrade_pending.json').exists()


def test_incomplete_branch_cannot_start_a_model_or_evaluator(tmp_path):
    from scripts.cef_alternating_launcher import run_folder
    (tmp_path/'workflow_upgrade_pending.json').write_text('{}')
    with pytest.raises(ValueError,match='upgrade did not complete'):
        run_folder({'manual_rounds':True},{},tmp_path,True,operation='next')
