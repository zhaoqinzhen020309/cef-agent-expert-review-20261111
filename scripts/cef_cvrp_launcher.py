"""Manual CVRP adapter: existing CEF engine, isolated external evaluation."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import sys

from cef.cli import claim_owner, freeze_runtime, load_env
from cef.config import load_json, validate, file_hash
from cef.cvrp_data import PROTOCOL, audit_rows
from cef.data import receipt
from cef.patch import digest
from cef.store import Archive, canonical
from cef.task_tools import _atomic
from cef.tasks import TaskAdapter

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/cvrp_eohs256/manifest.json'


def build_config(settings,folder):
    if not DATA.is_file():raise FileNotFoundError('Prepare data first: python .\\scripts\\prepare_cef_cvrp.py')
    data=load_json(DATA);audit_rows(data['train'])
    c=load_json(ROOT/'configs/cef_v1_3/tsp.template.json')
    seed=settings['seed'];workers=settings['workers'];source=ROOT/'cef/seeds/cvrp.py'
    data_settings=dict(data_seed=settings['data_seed'],solver_seed=seed,n_cities=settings['default_nodes'],
        generator_seconds=5,reference_seconds=settings['reference_seconds'],reference_iterations=settings['reference_iterations'],
        tool_max_turns=None,tool_timeout_s=15,tool_max_output_tokens=32768)
    c.update(task='cvrp',run_dir=str(folder/'search'),provider='deepseek',model=settings['model'],
        model_snapshot=settings['model'],endpoint=settings['endpoint'],api_key_env=settings['api_key_env'],
        route='direct',wire_api='chat_completions',stream=True,transport_retry_limit=1,
        model_sampling=dict(reasoning_effort='high',thinking=dict(type='enabled')),model_seed_support='unsupported',
        max_output_tokens=65536,request_timeout_s=600,stop_rule='iterations',max_iterations=None,manual_rounds=True,
        alternating_agents=True,evaluation_policy='joint_only',original_count=256,training_protocol=PROTOCOL,
        data_manifest=dict(task='cvrp',train=data['train'],test=[]),
        evaluation_seed_manifest={**{r['id']:seed for r in data['train']},
            **{f'supplement_{i:04d}':seed for i in range(64)}},
        solver_time_limit_s=settings['solver_seconds'],evaluation_workers=workers,memory_mb=1024,
        warm_start_source=str(source),warm_start_receipt=receipt(source),
        integrated_feedback_v1=True,agent_tool_loop_v1=True,agent_task_runtime_v2=True,
        measured_research_loop_v1=True,exploration_efficiency_v1=True,research_workflow_tools_v1=True,
        tool_max_turns=None,tool_timeout_s=15,tool_max_output_tokens=32768,tool_context_window_tokens=131072,
        common_start_probe=False,console_progress=True,alternating_data_config=data_settings,
        terminal_selection=dict(count=64,seed=settings['data_seed']),preflight_dir=str(folder/'preflight'),
        baseline_source_manifest=dict(source_version=receipt(source),algorithm_boundary='complete CVRP Python solver',
            run_parameters=dict(time_limit_s=settings['solver_seconds'],seed=seed)),
        reference_manifest=dict(training='EoH-S author-published feasible LKH costs, not recertified optima',
            test='CVRPLIB original-distance published reference costs; isolated evaluation',
            distance_rule='instance original distance_matrix; continuous synthetic and EUC_2D integer CVRPLIB',
            reference_files=[receipt(DATA)]),
        implementation_source_manifest=[receipt(p) for p in sorted((ROOT/'cef').rglob('*.py'))]+
            [receipt(Path(__file__)),receipt(ROOT/'runCEFCVRP.py')])
    c['environment_manifest']=dict(python=sys.version,
        dependencies={name:importlib.metadata.version(name) for name in ('numpy','openai','httpx','pyvrp','vrplib')},
        hardware=dict(platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),logical_cpus=os.cpu_count()),
        worker_resources=dict(concurrency=workers,threads=1,memory_mb=1024,isolation='restricted fresh Windows Job worker'))
    return validate(c)


def test_config(settings):
    data=load_json(DATA)
    return dict(task='cvrp',instances=data['test'],seconds=settings['test_seconds'],seed=settings['seed'],
        workers=settings['workers'],metric='cvrplib_original_distance_reference_gap_pct_v1',
        data_receipt=receipt(DATA))


def boundary(folder):
    a=Archive(folder/'search');done=a.of('round_complete');requests=a.of('manual_step_requested')
    if not done or requests and requests[-1]['target_round']>len(done):
        raise ValueError('Complete the pending round with --resume before evaluation or --next')
    return done[-1]['round']


def evaluate(folder):
    """No model, data provider, training archive writes, or selection by test score."""
    number=boundary(folder);cfg=load_json(folder/'test_config.json')
    if file_hash(cfg['data_receipt']['path'])!=cfg['data_receipt']['sha256']:raise ValueError('test manifest changed')
    finished_records=Archive(folder/'search').of('manual_finished');finished=bool(finished_records)
    source=folder/'search/best_solver.py' if finished else folder/'rounds'/f'{number:03d}'/'best_solver.py'
    text=source.read_text(encoding='utf-8')
    if finished and (digest(text)!=load_json(folder/'search/result.json')['best']['source_hash'] or
            digest(text)!=finished_records[-1]['source_hash']):
        raise ValueError('finished solver export changed')
    out=folder/'external_evaluation'/('final' if finished else f'round_{number:03d}');out.mkdir(parents=True,exist_ok=True)
    identity=dict(source_hash=digest(text),seconds=cfg['seconds'],seed=cfg['seed'],workers=cfg['workers'],
        metric=cfg['metric'],instances=cfg['instances'])
    frozen=out/'identity.json'
    if frozen.exists() and load_json(frozen)!=identity:raise ValueError('evaluation identity changed')
    if not frozen.exists():_atomic(frozen,canonical(identity))
    from cef.runner import Runner
    adapter=TaskAdapter('cvrp');runner=Runner(cfg['seconds'],1024);results={};pending=[]
    for row in cfg['instances']:
        if file_hash(row['path'])!=row['sha256']:raise ValueError('test matrix changed: '+row['id'])
        path=out/(row['id']+'.json')
        if path.exists():results[row['id']]=load_json(path)
        else:pending.append(row)
    def run(row):
        result=runner.case(text,adapter,adapter.load(row),cfg['seed'])
        return dict(instance_id=row['id'],reference=row['reference'],**result)
    with ThreadPoolExecutor(max_workers=cfg['workers']) as pool:
        for offset in range(0,len(pending),cfg['workers']):
            if (folder/'search/pause.request').exists():
                print('External evaluation paused; repeat --evaluate to continue');return 0
            futures={pool.submit(run,row):row for row in pending[offset:offset+cfg['workers']]}
            for future in as_completed(futures):
                row=futures[future];result=future.result();results[row['id']]=result
                _atomic(out/(row['id']+'.json'),canonical(result))
                print(f'CVRPLIB | {len(results)}/{len(cfg["instances"])} | {row["id"]} | valid={result["valid"]}',flush=True)
    ordered=[results[r['id']] for r in cfg['instances']];valid=all(r['valid'] for r in ordered)
    summary=dict(round=number,source_hash=digest(text),metric=cfg['metric'],valid=valid,total=len(ordered),
        valid_count=sum(r['valid'] for r in ordered),gap_pct=statistics.fmean(r['fitness'] for r in ordered) if valid else None,
        seconds=cfg['seconds'],seed=cfg['seed'],per_instance=ordered,
        scope='External test only; not visible to Agents and not used for candidate selection')
    _atomic(out/'summary.json',canonical(summary))
    print(f'Round {number} | CVRPLIB135 | valid={summary["valid_count"]}/{len(ordered)} | gap={summary["gap_pct"]}')
    print('Results: '+str(out/'summary.json'))
    return 0 if valid else 1


def main(settings,argv=None):
    parser=argparse.ArgumentParser(description='CVRP manual CEF rounds')
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true')
    for action in ('next','resume','pause','evaluate','finish','select'):group.add_argument('--'+action,type=Path)
    args=parser.parse_args(argv)
    folder=next((getattr(args,k) for k in ('next','resume','pause','evaluate','finish','select') if getattr(args,k)),None)
    if args.check:
        build_config(settings,Path(settings['output_dir'])/'check_only')
        test=test_config(settings)
        for row in test['instances']:
            if file_hash(row['path'])!=row['sha256']:raise ValueError('test file changed')
            TaskAdapter('cvrp').load(row)
        print(f'CVRP configuration OK | manual rounds | original=256 | supplement=64 | weights=50%/50% | test={len(test["instances"])} | workers={settings["workers"]}')
        return 0
    if folder is None:
        folder=Path(settings['output_dir'])/datetime.now().strftime('cvrp_s'+str(settings['seed'])+'_%Y%m%d_%H%M%S_%f')
        c=build_config(settings,folder);folder.mkdir(parents=True,exist_ok=False)
        _atomic(folder/'search_config.json',canonical(c));_atomic(folder/'test_config.json',canonical(test_config(settings)))
    else:
        folder=folder.resolve();c=load_json(folder/'search_config.json')
    root=folder/'search';root.mkdir(exist_ok=True)
    if args.pause:
        _atomic(root/'pause.request','user requested pause\n');print('Pause requested at next safe boundary');return 0
    lock=claim_owner(root)
    try:
        if args.evaluate:
            (root/'pause.request').unlink(missing_ok=True)
            return evaluate(folder)
        validate(c)
        if args.next:boundary(folder)
        if args.resume or args.next:(root/'pause.request').unlink(missing_ok=True)
        load_env(ROOT/'.env')
        from cef.alternating import AlternatingEngine
        from cef.cvrp_agents import CVRPDataProvider
        from cef.ledger import BudgetLedger
        from cef.model import Model
        from cef_log_output import RunLog
        archive=Archive(root);ledger=BudgetLedger(archive,{},enforce_limits=False)
        if args.finish or args.select:model=None
        else:
            gate=Path(c['preflight_dir'])/'receipt.json'
            from cef.preflight import preflight,receipt_matches
            if not gate.exists():
                print('Preflight: complete code response',flush=True)
                report=preflight(c)
            else:report=load_json(gate)
            if not receipt_matches(c,report):raise RuntimeError('CVRP preflight failed; see '+str(gate))
            model=Model(c,archive,ledger)
        freeze_runtime(root,c)
        engine=AlternatingEngine(c,model,CVRPDataProvider(c['alternating_data_config'],model))
        # Only digests are kept in host memory; test matrices/results never enter model materials.
        private=load_json(folder/'test_config.json');adapter=TaskAdapter('cvrp')
        engine._private_eval_hashes={digest(canonical(adapter.solver_input(adapter.load(r)))) for r in private['instances']}
        print(f'CVRP | model={c["model"]} | workers={c["evaluation_workers"]} | manual rounds\nRun: {folder}',flush=True)
        with RunLog(folder):
            if args.finish:result=engine.finish_manual()
            elif args.select:engine.select_output();return 0
            else:result=engine.run(manual_next=bool(args.next))
        print('Status: '+result['status']+' | '+str(result.get('reason','')))
        for action in ('evaluate','next','resume','pause','finish'):
            print(f'{action.title()}: python .\\runCEFCVRP.py --{action} "{folder}"')
        return 1 if result['status'] in ('failed','blocked','waiting_reference') else 0
    finally:lock.unlink(missing_ok=True)
