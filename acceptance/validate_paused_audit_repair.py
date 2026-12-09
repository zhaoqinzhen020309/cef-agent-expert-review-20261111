"""Exercise restoration of the actual saved Planner, stopping at its pause flag."""
import sys,json,hashlib
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.cli import claim_owner
from cef.config import validate
from cef.alternating import AlternatingEngine
from cef.tool_session import TaskPaused
from cef.data import audit_supplement,audit_training,SUPPLEMENT_PROTOCOL
RUN=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else ROOT/'experiments/cef_runtime_v2/tsp_s2025_20261108_010857_877677_recovered_20261108_105347'
OUT=ROOT/'acceptance/scip_formal_audit_20261108';OUT.mkdir(exist_ok=True)
lease=claim_owner(RUN/'search')
try:
    config=validate(json.loads((RUN/'search_config.json').read_text()))
    engine=AlternatingEngine(config,None)
    counts=lambda:{kind:len(engine.archive.of(kind)) for kind in ('provider_request','provider_response','execution','agent_tool_execution_start','agent_tool_execution_complete')}
    before=counts()
    def forbid(*args,**kwargs):raise AssertionError('acceptance must not call a model')
    engine.model=SimpleNamespace(config=config,archive=engine.archive,exchange=forbid)
    try:engine.request('planner',{},'step_0:planner')
    except TaskPaused:pass
    else:raise AssertionError('saved Planner must stop at the retained pause flag')
    after=counts();assert before==after,(before,after)
    rows=[json.loads(p.read_text())['row'] for p in sorted((RUN/'rounds/001/data/cases').glob('*/prepared.json'))]
    audit_supplement(rows)
    try:audit_training('tsp',config['data_manifest']['train'][:64]+rows,SUPPLEMENT_PROTOCOL)
    except ValueError as error:
        assert str(error)=='duplicate original/supplement instance'
        rejection=str(error)
    else:raise AssertionError('actual duplicated proposal must not be accepted')
    provenance=json.loads((RUN/'recovery_provenance.json').read_text())
    for key in ('source_config','source_search_journal'):
        record=provenance[key];assert hashlib.sha256(Path(record['path']).read_bytes()).hexdigest()==record['sha256']
    report=dict(status='paused',model_requests=0,new_tool_executions=0,actual_planner_restored=True,
                saved_response_count=len(engine.archive.of('provider_response')),prepared_scip_records_passed=len(rows),
                formal_duplicate_rejection=rejection,source_run_unchanged=True,repaired_run=str(RUN))
    (OUT/('paused_replay_'+RUN.name.rsplit('_recovered_',1)[-1]+'.json')).write_text(json.dumps(report,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(report))
finally:lease.unlink()
