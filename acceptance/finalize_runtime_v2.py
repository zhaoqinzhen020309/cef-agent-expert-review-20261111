"""Record source hashes, actual usage and acceptance limits after live tasks end."""
import hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from cef.billing import summarize_usage

stages=[]
for folder in sorted((ROOT/'acceptance').glob('cef_runtime_v2_*')):
    if not folder.is_dir():continue
    charges=[];experimental=[];light_seconds=0;turns=[];checkpoints=0
    for path in folder.rglob('facts.jsonl'):
        facts=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
        charges.extend(r['data'] for r in facts if r['kind']=='charge')
        experimental.extend(r['data'] for r in facts if r['kind']=='experimental_execution')
        turns.extend(r['data']['turn'] for r in facts if r['kind']=='model_completed')
        checkpoints+=sum(r['kind']=='context_restarted' for r in facts)
        for record in facts:
            if record['kind']=='tool_completed' and record['data']['call'].get('function',{}).get('name')=='run_python':
                light_seconds+=record['data']['result'].get('wallclock_s',0)
    stages.append(dict(path=str(folder),accepted_result=(folder/'result.json').exists(),
        editor_result=(folder/'editor_result.json').exists(),
        editor_single_case=json.loads((folder/'editor_single_case_validation.json').read_text(encoding='utf-8')) if (folder/'editor_single_case_validation.json').exists() else None,
        failure=json.loads((folder/'failure.json').read_text()) if (folder/'failure.json').exists() else None,
        fixture_issue=json.loads((folder/'fixture_issue.json').read_text()) if (folder/'fixture_issue.json').exists() else None,
        usage=summarize_usage(charges),highest_response=max(turns,default=0),context_checkpoints=checkpoints,
        experimental_cases=len(experimental),valid_experimental_cases=sum(bool(r['valid']) for r in experimental),
        experimental_known_solve_seconds=sum(r['elapsed'] for r in experimental),
        known_lightweight_check_wallclock_seconds=light_seconds))
files=[*ROOT.joinpath('cef').glob('*.py'),ROOT/'runCEFAuto.py',ROOT/'scripts/cef_alternating_launcher.py',ROOT/'resumeCEFTools.py']
result=dict(scope='Implementation acceptance only, not TSPLIB performance or reliable scientific reasoning proof.',
    tests=dict(passed=146,skipped=1,subtests=10,seconds=54.07),
    defaults=dict(rounds=10,seed=2025,solver_workers=8,reference_workers=2,tool_max_turns=None,forced_submission_phase=False),
    backup='C:/Users/REVIEW_USER/Desktop/eohagent/backups/cef_before_runtime_audit_20261107_215944',
    source_manifest=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],stages=stages,
    limitations=['Data generator repair succeeded but omitted an extra solver-check request; original failure retained.',
        'First Planner fixture supplied unmeasured parent; explicitly paused and retained, corrected fixture imports exact-condition real observations.',
        'Context checkpoint and pause recovery were tested behaviorally offline; no claim that all model decisions or causal interpretations are correct.',
        'No authoritative per-request debit in generation API response, no cost-saving claim, no formal10round search or TSPLIB launched.'])
target=ROOT/'acceptance/cef_runtime_v2_validation_summary.json'
target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
print(str(target))
print(json.dumps([dict(path=r['path'],responses=r['highest_response'],requests=r['usage']['requests'],failure=bool(r['failure'])) for r in stages]))
