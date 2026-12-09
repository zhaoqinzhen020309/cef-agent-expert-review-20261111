"""Continue the actual accepted Planner handoff; no full formal experiment."""
import hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.alternating import AlternatingEngine
from cef.billing import summarize_usage
from cef.cli import load_env
from cef.model import Model
from cef.patch import compose
from cef.tool_agents import run_algorithm_task
from cef.runner import Runner

folder=ROOT/'acceptance/cef_runtime_v2_planner_20261107_223217'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
facts=[json.loads(line) for line in (folder/'search/facts.jsonl').read_text(encoding='utf-8').splitlines()]
config=next(r['data'] for r in facts if r['kind']=='manifest')
engine=AlternatingEngine(config,None)
decision=read(folder/'result.json');assert decision['action']=='revise' and decision['edit_count']==2
load_env(ROOT/'.env');engine.model=Model(config,engine.archive,engine.ledger)
before=len(engine.archive.of('charge'))
save(folder/'editor_acceptance_runtime.json',dict(scope='Acceptance-only Editor handoff and one training execution; no formal search',
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'cef').glob('*.py')}))
try:
    payload=engine.editor_context(decision['parent_or_target_id'],decision,2)
    result=run_algorithm_task(engine,engine.model,'editor',payload,'acceptance:editor')
    save(folder/'editor_result.json',result)
    source=compose(payload['parent_code'],result)['PAB']
    (folder/'editor_complete_solver.py').write_text(source,encoding='utf-8',newline='\n')
    prior=engine.archive.of('execution')
    worst=max(prior,key=lambda row:row['fitness'])['instance_id']
    row=next(row for row in engine.rows if row['id']==worst)
    instance=engine.adapter.load(row)
    observed=Runner(engine.runner.limit,engine.runner.memory_mb).case(source,engine.adapter,instance,
        config['evaluation_seed_manifest'][row['id']],research_request=dict(kind='trace',trace_policy=config.get('trace_policy',{})))
    save(folder/'editor_single_case_validation.json',dict(instance_id=worst,solver_time_limit_s=engine.runner.limit,
        actual=observed,scope='one training case execution only; no candidate ranking or TSPLIB performance claim'))
    if not observed['valid']:raise RuntimeError('Editor module failed single-case execution: '+str(observed.get('error')))
    print('Editor handoff completed | legal complete PAB | one real TSP100 case passed',flush=True)
except BaseException as exc:
    save(folder/'editor_failure.json',dict(type=type(exc).__name__,error=str(exc)));raise
finally:
    save(folder/'editor_usage.json',summarize_usage(engine.archive.of('charge')[before:]))
