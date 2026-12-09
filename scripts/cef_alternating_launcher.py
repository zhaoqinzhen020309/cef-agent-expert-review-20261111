"""One manual entry: paired data/algorithm rounds, recovery, then one final test."""
import argparse
import copy
from datetime import datetime,timedelta,timezone
import json
import math
import os
import uuid
from pathlib import Path

from cef.alternating import AlternatingEngine,DataRoundProvider
from cef.billing import balance_snapshot,summarize_usage,balance_changes
from cef.cli import claim_owner,freeze_runtime,load_env
from cef.config import validate,load_json,file_hash
from cef.data import receipt,audit_test
from cef.instance_design import write_json
from cef.ledger import BudgetLedger
from cef.model import Model
from cef.parent_selection import DEFAULT_FIXED64_TOLERANCE_PP, FINALIZATION_MODES
from cef.patch import check_source
from cef.reporting import final_test,verify_export
from cef.store import Archive,canonical
from cef.task_tools import _atomic
from cef.tool_session import TaskPaused
from scripts.cef_launcher import build_config,matching_receipt,ENV_FILE,API_KEY_ENV,ROOT
from scripts.prepare_cef_training import build_data_model_config


RESEARCH_LAUNCH_OPTIONS = ('selection_mode','fixed64_tolerance_pp','require_paired_evidence',
                           'min_paired_cases','algorithm_max_turns','data_max_turns')


def solver_submission_enabled(settings):
    return settings.get('solver_submission_v1') and not (
        settings.get('parent_selection_trial') or settings.get('fixed_training_panel'))


def add_research_launch_options(parser, *, hidden=False):
    def help_text(description):
        return argparse.SUPPRESS if hidden else description

    def tolerance(value):
        number=float(value)
        if not math.isfinite(number) or number<0:
            raise argparse.ArgumentTypeError('must be nonnegative and finite')
        return number

    def positive_int(value):
        number=int(value)
        if number<1:raise argparse.ArgumentTypeError('must be a positive integer')
        return number

    parser.add_argument('--selection-mode',choices=FINALIZATION_MODES,
        help=help_text('training round winner criterion for a new run (default: scale_balanced)'))
    parser.add_argument('--fixed64-tolerance-pp',type=tolerance,
        help=help_text('maximum fixed64 regression for scale_balanced, in percentage points (default: 0.015)'))
    parser.add_argument('--require-paired-evidence',action=argparse.BooleanOptionalAction,default=None,
        help=help_text('require paired training evidence before solver submission (default: enabled)'))
    parser.add_argument('--min-paired-cases',type=positive_int,
        help=help_text('minimum paired training cases for a new run (default: 4)'))
    parser.add_argument('--algorithm-max-turns',type=positive_int,
        help=help_text('maximum algorithm Agent requests per task (default: 96)'))
    parser.add_argument('--data-max-turns',type=positive_int,
        help=help_text('maximum data Agent requests per task (default: 96)'))


def research_launch_overrides(args):
    return {key:getattr(args,key) for key in RESEARCH_LAUNCH_OPTIONS if getattr(args,key,None) is not None}


def fixed_training_panel(engine, round_number, parent):
    """Use the prepared panel without starting a data-design session."""
    if round_number != 1 and not engine.config.get('parent_selection_trial'):
        raise ValueError('this fixed-panel experiment is limited to one round')
    data=copy.deepcopy(engine.frozen_config['data_manifest'])
    data['train']=engine.prepare_training_rows(data['train'])
    previous=data['supplement_manifest']
    supplement=load_json(previous['path'])
    supplement['train']=data['train'][engine.config.get('original_count',64):]
    path=engine.archive.root.parent/'rounds'/f'{round_number:03d}'/'data'/'fixed_supplement.json'
    if path.exists():
        if load_json(path)!=supplement:raise ValueError('fixed measured supplement changed')
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        write_json(path,supplement)
    data['supplement_manifest']=receipt(path)
    return data


def build_auto_config(settings,folder,seed):
    rounds=settings['rounds']
    manual=rounds is None
    if not manual and (type(rounds) is not int or rounds<1):raise ValueError('rounds must be None (manual) or a positive integer')
    c,test=build_config(seed,folder,dict(settings,iterations=1 if manual else rounds,evaluation_policy='joint_only',
        supplement_manifest=settings['initial_supplement']))
    source=Path(settings['initial_solver']).resolve()
    check_source(source.read_text(encoding='utf-8-sig'),require_research=c['common_start_probe'])
    c.update(alternating_agents=True,warm_start_source=str(source),warm_start_receipt=receipt(source))
    if settings.get('external_suite'):
        if settings['external_suite']!='TSPLIB60':raise ValueError('unknown external evaluation suite')
        suite=load_json(ROOT/'data/tsplib60_original_distance_manifest.json')
        audit_test('tsp',suite['instances'])
        c['data_manifest']['test']=suite['instances']
        c['external_suite']='TSPLIB60'
        c['reference_manifest']['test']='TSPLIB60: agreed 29 + 31 ordinary EUC_2D instances; original published reference values'
        c['reference_manifest']['reference_files'].append(receipt(ROOT/'data/tsplib60_original_distance_manifest.json'))
        test.update(instances=suite['instances'],evaluation_seeds={f'{r["id"]}:{repeat}':seed
            for r in suite['instances'] for repeat in range(test['test_repeats'])})
    relative=settings.get('training_protocol')=='relative_baseline_dynamic_v1'
    if settings.get('training_protocol') and not relative:
        raise ValueError('unknown alternating training protocol')
    if relative:
        c.update(training_protocol=settings['training_protocol'],relative_baseline_source=receipt(source),
                 training_city_counts=settings.get('training_city_counts',[100,500,1000]))
        c['data_manifest']['training_protocol']=settings['training_protocol']
        c['historical_comparison_sources']=[receipt(p) for p in settings.get('historical_comparison_sources',[])]
        if settings.get('branch_provenance'):
            c['branch_provenance']=receipt(settings['branch_provenance'])
    if manual:c.update(manual_rounds=True,max_iterations=None)
    if settings.get('algorithm_focus'):
        c['algorithm_focus']=copy.deepcopy(settings['algorithm_focus'])
    if settings.get('fixed_training_panel'):
        trial=settings.get('parent_selection_trial')
        if not relative or (not manual and not trial):
            raise ValueError('fixed training panel requires a relative-baseline search and an explicit multi-round trial')
        c['fixed_training_panel']=True
        if trial:
            c['parent_selection_trial']=copy.deepcopy(trial)
    if settings.get('round_benchmark'):c['round_benchmark']=True
    if 'evaluate_each_round' in settings:c['evaluate_each_round']=settings['evaluate_each_round']
    if settings.get('baseline_benchmark'):
        c['baseline_benchmark']=receipt(settings['baseline_benchmark'])
    if settings.get('integrated_feedback_v1'):
        c['integrated_feedback_v1']=True
    if settings.get('measured_research_loop_v1'):
        if not settings.get('agent_task_runtime_v2'):raise ValueError('measured research requires runtime v2')
        c['measured_research_loop_v1']=True
        c['tool_context_window_tokens']=settings.get('tool_context_window_tokens',1000000)
    if settings.get('exploration_efficiency_v1'):
        if not settings.get('measured_research_loop_v1'):raise ValueError('efficient exploration requires the measured research loop')
        c['exploration_efficiency_v1']=True
    if settings.get('research_workflow_tools_v1'):
        c['research_workflow_tools_v1']=True
    if settings.get('research_policy_registry'):
        if not (settings.get('agent_task_runtime_v2') and settings.get('agent_tool_loop_v1')):raise ValueError('research programs require native runtime v2')
        c['research_policy_registry']=str(Path(settings['research_policy_registry']).resolve())
    if settings.get('data_discrimination_v1'):
        if not settings.get('agent_task_runtime_v2'):raise ValueError('paired data requires native runtime v2')
        c.update(data_discrimination_v1=True,data_policy_registry=str(Path(settings['data_policy_registry']).resolve()))
    if solver_submission_enabled(settings):
        c.update(solver_submission_v1=True,require_paired_evidence=settings.get('require_paired_evidence',True),
            min_paired_cases=settings.get('min_paired_cases',4),algorithm_max_turns=settings.get('algorithm_max_turns',96),
            data_max_turns=settings.get('data_max_turns',96),finalization_selection=dict(
                mode=settings.get('selection_mode','scale_balanced'),
                fixed64_tolerance_pp=settings.get('fixed64_tolerance_pp',DEFAULT_FIXED64_TOLERANCE_PP)),
            acceptance_note='Whole solver candidates receive formal scores on the current frozen training panel.')
    elif settings.get('terminal_selection'):
        c['terminal_selection']=dict(count=settings.get('selection_sample_count',64),seed=settings['data_seed'])
    if settings.get('stable_selection'):
        from cef.integrated_data import rules_from_manifest
        c['stable_selection']=dict(protocol='synthetic_stable_selection_v1',
            count=settings.get('selection_count',64),city_counts=settings.get('selection_city_counts',[100,500,1000]),
            rules=rules_from_manifest(load_json(settings['initial_supplement'])),seed=settings['data_seed'],
            solver_seed=seed,
            baseline_source=source.read_text(encoding='utf-8-sig'),generator_seconds=settings.get('tool_timeout_s',10))
    if settings.get('agent_tool_loop_v1') and c.get('integrated_feedback_v1'):
        c.update(agent_tool_loop_v1=True,tool_max_turns=settings.get('tool_max_turns',None if settings.get('agent_task_runtime_v2') else 32),
            tool_timeout_s=settings.get('tool_timeout_s',10),tool_max_output_tokens=settings.get('tool_max_output_tokens',32768))
        if settings.get('agent_task_runtime_v2'):c['agent_task_runtime_v2']=True
    c['baseline_source_manifest'].update(source_version=receipt(source),algorithm_boundary='explicit warm start complete solver; not original seed cold start')
    from runDataAgent import CONFIG as DATA
    data={k:str(v) if isinstance(v,Path) else v for k,v in DATA.items()}
    data.update(model=settings['model'],base_url=settings['base_url'],iterations=1,
        solver_seed=seed,data_seed=settings['data_seed'],workers=settings.get('workers',1),
        thinking=settings.get('data_thinking',False),max_output_tokens=settings.get('data_max_output_tokens',8192),
        solver_source=str(source),output_dir=str(Path(folder)/'rounds'))
    if relative:
        data.update(training_protocol=c['training_protocol'],training_city_counts=c['training_city_counts'],
                    relative_baseline_source=c['relative_baseline_source'])
    if c.get('integrated_feedback_v1'):data['integrated_feedback_v1']=True
    if c.get('agent_tool_loop_v1'):
        data.update(agent_tool_loop_v1=True,reference_workers=settings.get('reference_workers',2),
            tool_max_turns=c['tool_max_turns'],tool_timeout_s=c['tool_timeout_s'],
            tool_max_output_tokens=c['tool_max_output_tokens'])
    c['alternating_data_config']=data
    if not relative:
        from cef.reference_windows import backend_manifest
        c['reference_backend_manifest']=backend_manifest()
        for entry in c['reference_backend_manifest']['files']:
            if not Path(entry['path']).resolve().is_relative_to(ROOT.resolve()):continue
            if not any(r['path']==entry['path'] for r in c['implementation_source_manifest']):
                c['implementation_source_manifest'].append(entry)
    from cef.instance_design import validate_design_config
    validate_design_config(data)
    build_data_model_config(data,folder)
    initial=load_json(settings['initial_supplement'])
    evaluation=Path(initial['evaluation_record']['path']) if initial.get('evaluation_record') else Path(initial['train'][0]['source']['generator']['path']).with_name('evaluation.json')
    if evaluation.is_file():c['alternating_initial_evaluation']=receipt(evaluation)
    paths=[Path(__file__),ROOT/'runCEFAuto.py',ROOT/'scripts/prepare_cef_training.py']
    if relative:paths.append(ROOT/'runCEFResearch.py')
    if c.get('parent_selection_trial'):paths.append(ROOT/'runCEFTSPSelection.py')
    for path in paths:
        if not any(r['path']==str(path.resolve()) for r in c['implementation_source_manifest']):
            c['implementation_source_manifest'].append(receipt(path))
    return validate(c),test


def finish_search(engine,config,test,folder,result):
    if result.get('status') in ('waiting_reference','paused','blocked'):return None
    if result.get('status')!='finished':
        raise RuntimeError('alternating search incomplete; no final benchmark: '+str(result.get('reason',result.get('status'))))
    rounds=len(engine.archive.of('round_complete')) if config.get('manual_rounds') else config['max_iterations']
    if config.get('manual_rounds') and not engine.archive.of('manual_finished'):
        raise RuntimeError('manual search must be explicitly finished before final testing')
    if (result.get('status')!='finished' or result.get('completed_iterations')!=rounds or
            len(engine.archive.of('round_complete'))!=rounds or not result.get('best')):
        raise RuntimeError('alternating search incomplete; no final benchmark: '+str(result.get('reason','')))
    if config.get('round_benchmark') and not config.get('terminal_selection'):
        from cef.round_benchmark import monitor_round
        return monitor_round(engine,config,test,folder)
    folder=Path(folder)
    if (folder/'test/summary.json').is_file():
        # An explicit resume can reuse an already finished final evaluation.
        verify_export(config['run_dir'])
        freeze=load_json(folder/'test/freeze.json')
        if freeze['source_hash']!=result['best']['source_hash']:raise ValueError('final test belongs to another solver')
        if (freeze['benchmark']!=test['instances'] or freeze['test_repeats']!=test['test_repeats'] or
                freeze['seeds']!=test['evaluation_seeds']):raise ValueError('final test conditions differ from frozen configuration')
        return load_json(folder/'test/summary.json')
    if (folder/'test').exists():raise RuntimeError('incomplete final benchmark retained; no silent rerun')
    return final_test(config['run_dir'],folder/'test',test['instances'],test['test_repeats'],test['evaluation_seeds'])


def run_folder(config,test,folder,resume=False,*,operation='resume',clear_pause=True):
    if operation not in ('resume','next','finish','evaluate','select'):raise ValueError('invalid manual operation')
    if operation!='resume' and not (resume and config.get('manual_rounds')):
        raise ValueError('next/finish require an existing manual-round run')
    folder=Path(folder)
    if (folder/'workflow_upgrade_pending.json').exists():
        raise ValueError('workflow upgrade did not complete; this branch cannot run')
    if Path(config['run_dir']).resolve()!=(folder/'search').resolve():
        raise ValueError('config.run_dir must be this run folder/search')
    expected_seed=next(iter(config['evaluation_seed_manifest'].values()))
    if (test['instances']!=config['data_manifest']['test'] or test['test_repeats']!=config['test_repeats'] or
            test['evaluation_seeds']!={f'{r["id"]}:{repeat}':expected_seed for r in test['instances'] for repeat in range(test['test_repeats'])}):
        raise ValueError('test conditions differ from frozen search configuration')
    if not resume:
        folder.mkdir(parents=True,exist_ok=False)
        if not matching_receipt(config):config['connectivity_receipt']=str(folder/'preflight/receipt.json')
        write_json(folder/'search_config.json',config);write_json(folder/'test_config.json',test)
    elif not (folder/'search/facts.jsonl').exists():raise ValueError('resume requires a real search journal')
    load_env(ENV_FILE if ENV_FILE.is_file() else None)
    research=operation not in ('finish','evaluate','select')
    if research and not os.environ.get(API_KEY_ENV):raise ValueError('missing API authentication: '+API_KEY_ENV)
    before=balance_snapshot(config) if research else {}
    engine=None;data_archive=None;lease=None;summary=None
    try:
        if research and not matching_receipt(config):
            if resume:raise RuntimeError('matching complete-code preflight required for resume')
            from cef.preflight import preflight
            print('Preflight...',flush=True)
            gate=preflight(config)
            if not gate.get('passed'):raise RuntimeError('preflight failed; records retained')
        Path(config['run_dir']).mkdir(parents=True,exist_ok=True)
        lease=claim_owner(config['run_dir'])
        if resume and clear_pause and config.get('agent_task_runtime_v2'):
            (Path(config['run_dir'])/'pause.request').unlink(missing_ok=True)
        freeze_runtime(config['run_dir'],config)
        engine=AlternatingEngine(config,None)
        if operation=='select':
            return engine.select_output()
        if operation=='evaluate':
            from cef.round_benchmark import monitor_round
            measured=monitor_round(engine,config,test,folder)
            if measured is None:raise ValueError('complete the current round before evaluation')
            return measured
        if research:
            engine.model=Model(config,engine.archive,engine.ledger)
            if config.get('fixed_training_panel'):
                engine.data_provider=fixed_training_panel
            else:
                data_archive=Archive(folder/'data_agent')
                dc=build_data_model_config(config['alternating_data_config'],folder)
                data_model=Model(dc,data_archive,BudgetLedger(data_archive,{},enforce_limits=False))
                if not data_archive.of('provider_manifest'):
                    data_archive.add('provider_manifest',dict(config=dc))
                engine.data_provider=DataRoundProvider(config['alternating_data_config'],data_model)
        label='manual' if config.get('manual_rounds') else str(config['max_iterations'])
        print(f'Alternating CEF | model={config["model"]} | rounds={label} | workers={config["evaluation_workers"]}',flush=True)
        print('Run: '+str(folder),flush=True)
        if config.get('baseline_benchmark'):
            binding=config['baseline_benchmark']
            if file_hash(binding['path'])!=binding['sha256']:raise ValueError('baseline benchmark record changed')
            baseline=load_json(binding['path']);conditions=load_json(Path(binding['path']).with_name('freeze.json'))
            if (baseline.get('valid') and baseline.get('source_hash')==config['warm_start_receipt']['sha256'] and
                baseline.get('evaluation_metric')==test['instances'][0].get('evaluation_metric') and
                conditions.get('solver_time_limit_s')==config['solver_time_limit_s'] and
                conditions.get('workers')==config['evaluation_workers'] and conditions.get('seeds')==test['evaluation_seeds'] and
                [(r['id'],r['sha256'],r['reference'],r.get('evaluation_metric')) for r in conditions.get('benchmark',[])]==
                [(r['id'],r['sha256'],r['reference'],r.get('evaluation_metric')) for r in test['instances']]):
                print(f'Starting solver | TSPLIB_gap={baseline["mean_gap_pct"]:.6f}% | recorded evaluation',flush=True)
        existing=load_json(folder/'search/result.json') if (folder/'search/result.json').is_file() else None
        if operation=='finish':result=engine.finish_manual()
        elif config.get('manual_rounds'):result=engine.run(manual_next=operation=='next')
        elif (resume and existing and existing.get('status')=='finished' and
                len(engine.archive.of('round_complete'))==config['max_iterations']):result=existing
        else:result=engine.run()
        if config.get('round_benchmark') and config.get('evaluate_each_round',True) and result.get('status')=='paused':
            from cef.round_benchmark import monitor_round
            monitor_round(engine,config,test,folder)
        tested=finish_search(engine,config,test,folder,result)
        if tested is None:
            if result.get('status') in ('paused','blocked'):
                summary=dict(status=result['status'],rounds=len(engine.archive.of('round_complete')),reason=result['reason'])
                _atomic(folder/('status_'+result['status']+'.json'),json.dumps(summary,ensure_ascii=False,indent=2))
                print(result['status'].title()+': '+result['reason'],flush=True)
                if result['status']=='paused':
                    entry='runCEFResearch.py' if config.get('training_protocol')=='relative_baseline_dynamic_v1' else 'runCEFAuto.py'
                    if config.get('manual_rounds'):
                        count=len(engine.archive.of('round_complete'))
                        if count:print('Round results: '+str(folder/'rounds'/f'{count:03d}'/'round_summary.json'),flush=True)
                        print('Evaluate: python .\\'+entry+' --evaluate "'+str(folder)+'"',flush=True)
                        if config.get('terminal_selection'):
                            print('Select history: python .\\'+entry+' --select "'+str(folder)+'"',flush=True)
                        print('Next: python .\\'+entry+' --next "'+str(folder)+'"',flush=True)
                        print('Finish: python .\\'+entry+' --finish "'+str(folder)+'"',flush=True)
                    print('Resume: python .\\'+entry+' --resume "'+str(folder)+'"',flush=True)
                return summary
            summary=dict(status='waiting_reference',rounds=len(engine.archive.of('round_complete')),
                pending_round=len(engine.archive.of('round_complete'))+1,reason=result['reason'],
                protocol='alternating_data_algorithm_v1')
            name='reference_pending_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json'
            write_json(folder/name,summary)
            print(f'Reference work pending | round={summary["pending_round"]} | completed rounds retained; use --resume to continue',flush=True)
            return summary
        summary=dict(status='finished' if tested.get('valid') else 'invalid_test',rounds=len(engine.archive.of('round_complete')),
            best=result['best'],test=tested,protocol='alternating_data_algorithm_v1',
            warm_start=config['warm_start_receipt'])
        destination=folder/('resume_summary_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8]+'.json' if resume else 'launch_summary.json')
        write_json(destination,summary)
        if not tested.get('valid'):raise RuntimeError('final TSPLIB evaluation invalid; records retained')
        print(f'Completed | rounds={summary["rounds"]} | TSPLIB_gap={tested["mean_gap_pct"]:.6f}%',flush=True)
        return summary
    except TaskPaused as error:
        if engine is not None:engine.archive.add('paused',dict(reason=str(error),stage='terminal_selection'))
        flag='--select' if operation=='select' else '--finish'
        print('Paused: '+str(error),flush=True)
        print('Continue: python .\\runCEFAuto.py '+flag+' "'+str(folder)+'"',flush=True)
        return dict(status='paused',reason=str(error),stage='terminal_selection')
    finally:
        if lease is not None:lease.unlink()
        after=balance_snapshot(config) if research else {}
        charges=[];unresolved=0
        for stage,path in (('search',folder/'search'),('data',folder/'data_agent'),('preflight',folder/'preflight')):
            journal=path/'facts.jsonl'
            if not journal.is_file():continue
            a=Archive(path);charges.extend(a.of('charge'))
            unresolved+=max(0,len(a.of('provider_request'))-len(a.of('provider_response')))
        charges.extend(dict(resource='llm_tokens',amount=0,usage_known=False) for _ in range(unresolved))
        billing=dict(usage=summarize_usage(charges),account_balance_changes=balance_changes(before,after),
            authoritative_per_request_debit=None,scope='Cumulative provider usage; account change covers this invocation and may include other activity.')
        name='billing_summary.json' if not resume else 'billing_resume_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_'+uuid.uuid4().hex[:8]+'.json'
        write_json(folder/name,billing)


def run_until(config,test,folder,target,check=False):
    """Continue the same manual run to an absolute completed-round target."""
    if not config.get('manual_rounds'):raise ValueError('--auto requires a manual-round run')
    if type(target) is not int or target<1:raise ValueError('--until must be positive')
    archive=Archive(folder/'search')
    count=len(archive.of('round_complete'))
    if archive.of('manual_finished'):
        if config.get('terminal_selection') and target==count:
            if not check:run_folder(config,test,folder,True,operation='finish')
            else:print(f'Automatic completion resume OK | completed={count} | target={target}')
            return
        raise ValueError('search is already finished')
    if target<count:raise ValueError('target precedes completed rounds')
    if check:
        print(f'Automatic continuation OK | completed={count} | target={target}')
        return
    while count<target:
        run_folder(config,test,folder,True,operation='next')
        after=len(Archive(folder/'search').of('round_complete'))
        if (folder/'search/pause.request').exists():
            print('Automatic continuation paused at the requested boundary; repeat --auto when ready.',flush=True)
            return
        if after<=count:
            print('Automatic continuation paused; pending work retained. Repeat the same --auto command to continue.',flush=True)
            return
        count=after
    run_folder(config,test,folder,True,operation='finish' if config.get('terminal_selection') else 'evaluate')


def main(settings,argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--auto',type=Path,help='continue this existing manual run automatically')
    p.add_argument('--until',type=int,help='absolute total rounds for --auto, e.g. 10')
    p.add_argument('--resume',type=Path,help='resume an explicit existing run folder')
    p.add_argument('--next',type=Path,help='run one next round in an existing manual run; pending round is resumed first')
    p.add_argument('--finish',type=Path,help='finish a manual run at a complete round boundary and evaluate TSPLIB29')
    p.add_argument('--evaluate',type=Path,help='evaluate the completed round without continuing or finishing search')
    p.add_argument('--select',type=Path,help='compare historical complete programs on one shared historical challenge sample; no model calls')
    p.add_argument('--pause',type=Path,help='request a pause after the current evaluation/tool/model call finishes')
    p.add_argument('--recover-data',type=Path,help='offline recovery fork for a known reference-failed data stage; no API calls')
    if solver_submission_enabled(settings):add_research_launch_options(p)
    args=p.parse_args(argv)
    existing=(args.resume,args.next,args.finish,args.evaluate,args.select,args.pause,args.recover_data,args.auto)
    if sum(value is not None for value in existing)>1:
        p.error('choose one of --resume, --next, --finish, --evaluate, --select, --pause, --auto or --recover-data')
    overrides=research_launch_overrides(args)
    if any(existing) and overrides:p.error('selection and request options cannot change an existing run')
    settings=dict(settings,**overrides)
    if (args.auto is None)!=(args.until is None):p.error('--auto and --until must be supplied together')
    if args.auto:
        folder=args.auto.resolve();c=validate(load_json(folder/'search_config.json'));test=load_json(folder/'test_config.json')
        run_until(c,test,folder,args.until,args.check)
        return 0
    if args.pause:
        if args.resume or args.check or args.recover_data:raise ValueError('--pause is a separate command')
        folder=args.pause.resolve()
        saved=load_json(folder/'search_config.json')
        if not saved.get('agent_task_runtime_v2') or Path(saved['run_dir']).resolve()!=folder/'search':
            raise ValueError('safe pause requires a runtime-v2 run folder')
        if not (folder/'search/facts.jsonl').is_file():raise ValueError('active search journal required')
        _atomic(folder/'search/pause.request',json.dumps(dict(reason='user requested safe-boundary pause')))
        print('Pause requested; current work will finish before stopping.',flush=True)
        return 0
    if args.recover_data:
        if args.resume or args.check:raise ValueError('--recover-data is a separate offline command')
        from cef.data_recovery import recover_run
        folder=recover_run(args.recover_data)
        label='Recovered'
        if (folder/'recovery_provenance.json').is_file():
            number=load_json(folder/'recovery_provenance.json')['pending_round']
            if not (folder/'rounds'/f'{number:03d}'/'data/result.json').is_file():label='Reference work pending'
        print(label+': '+str(folder),flush=True)
        print('Resume: python .\\runCEFAuto.py --resume "'+str(folder)+'"',flush=True)
        return 0
    if args.resume or args.next or args.finish or args.evaluate or args.select:
        folder=(args.resume or args.next or args.finish or args.evaluate or args.select).resolve();c=validate(load_json(folder/'search_config.json'));test=load_json(folder/'test_config.json')
        if not c.get('alternating_agents'):raise ValueError('resume target is not an alternating run')
        if (args.next or args.finish or args.evaluate or args.select) and not c.get('manual_rounds'):raise ValueError('--next/--finish/--evaluate/--select require a manual-round run')
        if args.check:print('Alternating resume configuration OK');return 0
        if args.next or args.finish or args.evaluate or args.select:run_folder(c,test,folder,True,operation='select' if args.select else 'evaluate' if args.evaluate else 'next' if args.next else 'finish')
        else:run_folder(c,test,folder,True)
        return 0
    seeds=settings['seeds']
    if not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int or not 0<=s<2**32 for s in seeds):
        raise ValueError('distinct explicit uint32 solver seeds required')
    for seed in seeds:
        if settings.get('training_protocol')!='relative_baseline_dynamic_v1':
            from cef.reference_windows import ensure_backend_ready
            ensure_backend_ready()
        stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
        folder=Path(settings['output_dir']).resolve()/f'tsp_s{seed}_{stamp}'
        c,test=build_auto_config(settings,folder,seed)
        if args.check:
            label='manual (one round per command)' if c.get('manual_rounds') else str(c['max_iterations'])
            print(f'Alternating configuration OK | rounds={label} | seed={seed} | original=64 | supplement=64 | test={len(test["instances"])} | workers={c["evaluation_workers"]} | metric={c["data_manifest"]["evaluation_metric"]} | measured_research={c.get("measured_research_loop_v1",False)}')
            if c.get('stable_selection'):print(f'Selection | synthetic={c["stable_selection"]["count"]} | cities={c["stable_selection"]["city_counts"]} | metric=relative length to fixed baseline | paired_data={c.get("data_discrimination_v1",False)}')
            if c.get('parent_selection_trial'):
                spec=c['parent_selection_trial']
                large=sum(row.get('n_cities')==1000 for row in c['data_manifest']['train'][64:])
                print(f'Parent selection | rule={spec["rule"]} | thousand_city_cases={large} | '
                      f'original_tolerance_pp={spec["original_tolerance_pp"]}')
            if c.get('terminal_selection'):
                metric='relative length to fixed baseline' if c.get('training_protocol')=='relative_baseline_dynamic_v1' else 'reference gap percent'
                print(f'Selection | terminal historical sample={c["terminal_selection"]["count"]} | metric={metric} | no additional generated panel')
            if c.get('finalization_selection'):
                spec=c['finalization_selection']
                print(f'Round selection | mode={spec["mode"]} | fixed64_tolerance_pp={spec["fixed64_tolerance_pp"]}')
            if c.get('training_protocol')=='relative_baseline_dynamic_v1':
                print(f'Training | protocol={c["training_protocol"]} | cities={c["training_city_counts"]} | baseline={c["relative_baseline_source"]["sha256"][:12]} | exact_reference=not_required')
        else:run_folder(c,test,folder)
    return 0
