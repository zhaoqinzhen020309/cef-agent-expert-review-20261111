# 当前实现的源码证据

以下节选来自 2026-11-16 本地工作区。每个文件给出原始字节 SHA-256、原行号和所核对的代码。它们不是仓库旧 HEAD 的内容，也不构成运行成功或性能提升证据。

## E01 · `0921/runCEFAuto.py`

SHA-256: `5307b71a5a9bef7cd238d1d116d771cd76a4376431ec7fa7dcfcd30dec61add2`

原行号 9–49：

```python
   9 CONFIG=dict(
  10     model='deepseek-flash',
  11     base_url='https://api.deepseek.com',
  12     rounds=None,  # 每次运行一代后暂停；--next继续下一代。
  13     tsplib_metric='tsplib_original_distance_v1',
  14     round_benchmark=True,
  15     evaluate_each_round=False,  # 训练后暂停；手动--evaluate查看TSPLIB。
  16     baseline_benchmark=ROOT/'experiments/cef_manual_rounds/tsp_s2025_20261110_004744_291083/starting_solver_tsplib29_20261110_053821_722279/summary.json',
  17     seeds=[2025],
  18     data_seed=2025,
  19     workers=8,
  20     integrated_feedback_v1=True,
  21     agent_tool_loop_v1=True,
  22     agent_task_runtime_v2=True,
  23     measured_research_loop_v1=True,
  24     exploration_efficiency_v1=True,
  25     research_workflow_tools_v1=True,  # 原生候选提交、训练证据查询及生成器直接测量。
  26     research_policy_registry=ROOT/'research_strategies',  # 使用已实测选中的研究程序；不自动启动昂贵的RSI比较。
  27     data_discrimination_v1=True,
  28     data_policy_registry=ROOT/'data_research_strategies',
  29     terminal_selection=True,
  30     selection_sample_count=64,  # 搜索结束后，从历轮实际采用的挑战题中共同抽样；不另行合成选优题。
  31     tool_context_window_tokens=1_000_000,  # DeepSeek官方公布的上下文容量；不是响应次数或搜索停止条件。
  32     tool_max_turns=None,
  33     tool_timeout_s=10,
  34     tool_max_output_tokens=32768,
  35     reference_workers=1,  # 参考计算串行，降低本机内存峰值；算法评估仍8并行。
  36     data_thinking=False,
  37     data_max_output_tokens=32768,
  38     # 明确热启动；初始算法和既有数据经验均保存来源，不冒充冷启动。
  39     initial_solver=ROOT/'experiments/pab_common_start/tsp_s2025_20261031_003524_554089/search/best_solver.py',
  40     initial_supplement=ROOT/'data/agent_supplement/tsp100_seed2025/supplement_manifest.json',
  41     common_start_probe=True,
  42     probe_states=8,
  43     probe_seconds=3.,
  44     output_dir=ROOT/'experiments/cef_focused_tasks',
  45 )
  46 
  47 if __name__=='__main__':
  48     from cef_log_output import launch
  49     raise SystemExit(launch(CONFIG))
```

## E02 · `0921/cef_log_output.py`

SHA-256: `6a50ad31f3bcbb5000f006baf2206583da3453308478f13b521d335c5132b010`

原行号 137–142：

```python
 137 
 138 def launch(settings, argv=None):
 139     import scripts.cef_alternating_launcher as launcher
 140     original_run, original_validate = launcher.run_folder, launcher.validate
 141     run_entered=False
 142     def validate(config, *args, **kwargs):
```

## E03 · `0921/scripts/cef_alternating_launcher.py`

SHA-256: `64e08d617f508bef52847ee568f1b5fcc5ceb1c7aeaaa75752ec853bd177097a`

原行号 26–43：

```python
  26 
  27 def build_auto_config(settings,folder,seed):
  28     rounds=settings['rounds']
  29     manual=rounds is None
  30     if not manual and (type(rounds) is not int or rounds<1):raise ValueError('rounds must be None (manual) or a positive integer')
  31     c,test=build_config(seed,folder,dict(settings,iterations=1 if manual else rounds,evaluation_policy='joint_only',
  32         supplement_manifest=settings['initial_supplement']))
  33     source=Path(settings['initial_solver']).resolve()
  34     check_source(source.read_text(encoding='utf-8-sig'),require_research=c['common_start_probe'])
  35     c.update(alternating_agents=True,warm_start_source=str(source),warm_start_receipt=receipt(source))
  36     if settings.get('external_suite'):
  37         if settings['external_suite']!='TSPLIB60':raise ValueError('unknown external evaluation suite')
  38         suite=load_json(ROOT/'data/tsplib60_original_distance_manifest.json')
  39         audit_test('tsp',suite['instances'])
  40         c['data_manifest']['test']=suite['instances']
  41         c['external_suite']='TSPLIB60'
  42         c['reference_manifest']['test']='TSPLIB60: agreed 29 + 31 ordinary EUC_2D instances; original published reference values'
  43         c['reference_manifest']['reference_files'].append(receipt(ROOT/'data/tsplib60_original_distance_manifest.json'))
```

原行号 67–81：

```python
  67     if settings.get('exploration_efficiency_v1'):
  68         if not settings.get('measured_research_loop_v1'):raise ValueError('efficient exploration requires the measured research loop')
  69         c['exploration_efficiency_v1']=True
  70     if settings.get('research_workflow_tools_v1'):
  71         c['research_workflow_tools_v1']=True
  72     if settings.get('research_policy_registry'):
  73         if not (settings.get('agent_task_runtime_v2') and settings.get('agent_tool_loop_v1')):raise ValueError('research programs require native runtime v2')
  74         c['research_policy_registry']=str(Path(settings['research_policy_registry']).resolve())
  75     if settings.get('data_discrimination_v1'):
  76         if not settings.get('agent_task_runtime_v2'):raise ValueError('paired data requires native runtime v2')
  77         c.update(data_discrimination_v1=True,data_policy_registry=str(Path(settings['data_policy_registry']).resolve()))
  78     if settings.get('terminal_selection'):
  79         c['terminal_selection']=dict(count=settings.get('selection_sample_count',64),seed=settings['data_seed'])
  80     if settings.get('stable_selection'):
  81         from cef.integrated_data import rules_from_manifest
```

原行号 128–152：

```python
 128 def finish_search(engine,config,test,folder,result):
 129     if result.get('status') in ('waiting_reference','paused','blocked'):return None
 130     if result.get('status')!='finished':
 131         raise RuntimeError('alternating search incomplete; no final benchmark: '+str(result.get('reason',result.get('status'))))
 132     rounds=len(engine.archive.of('round_complete')) if config.get('manual_rounds') else config['max_iterations']
 133     if config.get('manual_rounds') and not engine.archive.of('manual_finished'):
 134         raise RuntimeError('manual search must be explicitly finished before final testing')
 135     if (result.get('status')!='finished' or result.get('completed_iterations')!=rounds or
 136             len(engine.archive.of('round_complete'))!=rounds or not result.get('best')):
 137         raise RuntimeError('alternating search incomplete; no final benchmark: '+str(result.get('reason','')))
 138     if config.get('round_benchmark') and not config.get('terminal_selection'):
 139         from cef.round_benchmark import monitor_round
 140         return monitor_round(engine,config,test,folder)
 141     folder=Path(folder)
 142     if (folder/'test/summary.json').is_file():
 143         # An explicit resume can reuse an already finished final evaluation.
 144         verify_export(config['run_dir'])
 145         freeze=load_json(folder/'test/freeze.json')
 146         if freeze['source_hash']!=result['best']['source_hash']:raise ValueError('final test belongs to another solver')
 147         if (freeze['benchmark']!=test['instances'] or freeze['test_repeats']!=test['test_repeats'] or
 148                 freeze['seeds']!=test['evaluation_seeds']):raise ValueError('final test conditions differ from frozen configuration')
 149         return load_json(folder/'test/summary.json')
 150     if (folder/'test').exists():raise RuntimeError('incomplete final benchmark retained; no silent rerun')
 151     return final_test(config['run_dir'],folder/'test',test['instances'],test['test_repeats'],test['evaluation_seeds'])
 152 
```

## E04 · `0921/cef/alternating.py`

SHA-256: `99f2159f7c8532e18f4220632b8084a918f657f4a214d785a2ac24c91cf56e11`

原行号 28–78：

```python
  28     def activate(self, epoch):
  29         artifact=epoch['artifact']
  30         if file_hash(artifact['path'])!=artifact['sha256']: raise ValueError('training epoch artifact changed')
  31         saved=load_json(artifact['path'])
  32         if saved['round']!=epoch['round']: raise ValueError('training epoch number mismatch')
  33         data=saved['data_manifest']
  34         self.validate_private_overlap(data['train'])
  35         c=copy.deepcopy(self.frozen_config)
  36         if not c.get('diagnostic_run'):
  37             audit_training('tsp',data['train'],data.get('training_protocol'))
  38             binding=data['supplement_manifest']
  39             if file_hash(binding['path'])!=binding['sha256']: raise ValueError('epoch supplement manifest changed')
  40             supplement=load_json(binding['path'])
  41             if (supplement.get('diagnostic') is not False or supplement.get('protocol')!=data.get('training_protocol') or
  42                     supplement['train']!=data['train'][64:]):
  43                 raise ValueError('epoch must bind formal supplemental training data')
  44         c.update(data_manifest=data,training_epoch=epoch['round'],
  45             evaluation_seed_manifest={r['id']:saved['solver_seed'] for r in data['train']})
  46         for key in ('state_selection_seed','probe_restart_seeds','research_contract_version',
  47                     'research_prompt_version','trace_policy','probe_seed_derivation'):
  48             c.pop(key,None)
  49         c=freeze_research_contract(c)
  50         self.config=c;self.training_epoch=epoch['round'];self.rows=data['train']
  51         self.augmented=bool(data.get('training_protocol'))
  52         self.adapter=TaskAdapter(c['task'],data.get('training_protocol'))
  53         self.eval_hash=digest(canonical(dict(epoch=epoch['round'],data=data,
  54             seeds=c['evaluation_seed_manifest'],time=c['solver_time_limit_s'],workers=self.workers,
  55             environment=c.get('environment_manifest'),runner=file_hash(Path(__file__).with_name('runner.py')))))
  56         if epoch.get('evaluation_hash') and epoch['evaluation_hash']!=self.eval_hash:
  57             raise ValueError('restored epoch evaluation conditions differ')
  58         if c.get('common_start_probe'):
  59             from .research import ResearchTools
  60             self.research=ResearchTools(self)
  61 
  62     def candidates(self):
  63         candidates={c['candidate_id']:dict(c) for c in self.archive.of('candidate')}
  64         for c in candidates.values():
  65             history=[m for m in self.archive.of('measurement') if m['candidate_id']==c['candidate_id']]
  66             measured=[m for m in history if m.get('config_hash')==self.eval_hash]
  67             c['eligibility']=bool(measured) and all(m['valid'] for m in measured)
  68             c['fitness']=statistics.fmean(m['fitness'] for m in measured) if c['eligibility'] else None
  69             c['evaluation_epoch']=self.training_epoch
  70             c['fitness_evaluation_hash']=self.eval_hash if measured else None
  71             past=[m for m in history if m.get('config_hash')!=self.eval_hash]
  72             if past:
  73                 c['historical_fitness']=past[-1]['fitness']
  74                 c['historical_evaluation_hash']=past[-1].get('config_hash')
  75             if self.augmented and measured:
  76                 c['training_group_scores']={g:statistics.fmean(m['training_group_scores'][g] for m in measured)
  77                     for g in ('original','supplement')} if c['eligibility'] else None
  78         return candidates
```

原行号 246–294：

```python
 246     def prepare_round(self):
 247         round_number=len(self.archive.of('round_complete'))+1
 248         existing=next((e for e in self.archive.of('training_epoch') if e['round']==round_number),None)
 249         if existing:
 250             self.activate(existing)
 251             incumbent=existing['incumbent_id']
 252         else:
 253             finished=self.archive.of('round_complete')
 254             incumbent=finished[-1]['winner']['candidate_id'] if finished else 'warm_start'
 255             parent=self.candidates()[incumbent]
 256             if self.data_provider is None: raise RuntimeError('data round provider is required to advance search')
 257             if self.config.get('console_progress'):
 258                 print(f'Round {round_number}'+(' | manual' if self.config.get('manual_rounds') else f'/{self.config["max_iterations"]}')+' | data design',flush=True)
 259             data=self.data_provider(self,round_number,parent)
 260             seeds=set(self.frozen_config['evaluation_seed_manifest'].values())
 261             if len(seeds)!=1:raise ValueError('alternating run requires one explicit solver seed')
 262             seed=next(iter(seeds))
 263             saved=dict(round=round_number,incumbent_id=incumbent,solver_seed=seed,data_manifest=data)
 264             folder=self.archive.root/'training_epochs';folder.mkdir(exist_ok=True)
 265             path=folder/f'{round_number:03d}.json'
 266             if path.exists():
 267                 if canonical(load_json(path))!=canonical(saved):raise ValueError('pending epoch artifact differs')
 268             else:write_json(path,saved)
 269             existing=dict(round=round_number,incumbent_id=incumbent,artifact=receipt(path))
 270             self.activate(existing)
 271             existing['evaluation_hash']=self.eval_hash
 272             self.archive.add('training_epoch',copy.deepcopy(existing))
 273         self.measure_current(incumbent,f'epoch_{round_number}:incumbent')
 274         if not self.candidates()[incumbent]['eligibility']:
 275             raise RuntimeError('incumbent invalid on current dataset; no unmeasured fallback')
 276 
 277     def close_round(self):
 278         if any(r['round']==self.training_epoch for r in self.archive.of('round_complete')):return
 279         winner=self.best()
 280         if not winner:raise RuntimeError('no measured winner in current epoch')
 281         if self.config.get('measured_research_loop_v1'):
 282             self.save_round_feedback(winner)
 283         self.archive.add('round_complete',dict(round=self.training_epoch,evaluation_hash=self.eval_hash,
 284             winner=copy.deepcopy(winner),completed_iterations=self.completed_iterations(),
 285             metric=self.adapter.fitness_metric['name']))
 286         if self.selector is not None and self.config.get('console_progress'):
 287             print(f'Selection | metric={winner["selection_metric"]} | value={winner["selection_score"]:.6f}%',flush=True)
 288         if self.config.get('manual_rounds'):self.save_manual_round()
 289         if self.config.get('console_progress'):
 290             label=str(self.training_epoch) if self.config.get('manual_rounds') else f'{self.training_epoch}/{self.config["max_iterations"]}'
 291             from .relative_baseline import active
 292             field='training_score' if active(self.config) else 'current_gap'
 293             print(f'Round {label} completed | {field}={winner["fitness"]:.6f}%',flush=True)
 294 
```

原行号 314–373：

```python
 314     def finish_manual(self):
 315         if not self.config.get('manual_rounds'):raise ValueError('explicit finish is for manual-round runs only')
 316         count=len(self.archive.of('round_complete'))
 317         requests=self.archive.of('manual_step_requested')
 318         if (not count or self.training_epoch!=count or self.completed_iterations()!=count or
 319                 requests and requests[-1]['target_round']>count):
 320             raise ValueError('finish requires a completed round boundary; resume the pending round first')
 321         selection=self.select_output() if self.config.get('terminal_selection') else None
 322         winner=selection['winner'] if selection is not None else self.best()
 323         if not winner:raise ValueError('no evaluated winner to freeze')
 324         identity=dict(rounds=count,source_hash=winner['source_hash'],evaluation_hash=self.eval_hash)
 325         prior=self.archive.of('manual_finished')
 326         if prior and prior[-1]!=identity:raise ValueError('frozen manual search identity changed')
 327         result_path=self.archive.root/'result.json'
 328         if prior and result_path.is_file():
 329             saved=load_json(result_path)
 330             if saved.get('status')=='finished':
 331                 if canonical(saved.get('best'))!=canonical(winner) or digest((self.archive.root/'best_solver.py').read_text(encoding='utf-8'))!=winner['source_hash']:
 332                     raise ValueError('frozen manual output changed')
 333                 return saved
 334         if not prior:self.archive.add('manual_finished',identity)
 335         self.save_manual_round()
 336         return self.export('finished','user finished manual search at completed round boundary',selection=selection)
 337 
 338     def select_output(self, *, allow_execute=True):
 339         if not self.config.get('terminal_selection'):
 340             raise ValueError('this frozen run does not use terminal common selection')
 341         from .terminal_selection import TerminalSelector
 342         result=TerminalSelector(self).select(allow_execute=allow_execute)
 343         if allow_execute and self.config.get('console_progress'):
 344             print(f'Common selection | candidates={len(result["scores"])} | historical_pool={result["pool_count"]} | sample={result["sample_count"]}',flush=True)
 345             from .relative_baseline import active
 346             field='training_score' if active(self.config) else 'gap'
 347             print(f'Selected | {result["winner"]["candidate_id"]} | {field}={result["winner"]["selection_score"]:.6f}%',flush=True)
 348             print('Selection results: '+result['summary'],flush=True)
 349         return result
 350 
 351     def export(self,status,reason,*,selection=None):
 352         if status=='finished' and self.config.get('terminal_selection'):
 353             if selection is None:selection=self.select_output()
 354             return super().export(status,reason,best_override=selection['winner'],selection=selection)
 355         return super().export(status,reason)
 356 
 357     def save_round_feedback(self,winner):
 358         from .integrated_data import save_json
 359         if any(r['round']==self.training_epoch for r in self.archive.of('round_feedback')):return
 360         measurements=[m for m in self.archive.of('measurement') if m['config_hash']==self.eval_hash]
 361         ids={eid for m in measurements for eid in m['execution_ids']}
 362         records=[r for r in self.archive.of('execution') if r['execution_id'] in ids]
 363         comparisons=[r for r in self.comparison_report() if r['evaluation_hash']==self.eval_hash]
 364         from .research_progress import progress_view
 365         header=dict(research_progress=progress_view(self.archive),round=self.training_epoch,evaluation_hash=self.eval_hash,winner=copy.deepcopy(winner),
 366             comparisons=comparisons,measurement_count=len(measurements),
 367             failed_executions=sum(not r['valid'] for r in records),unit='percent',metric=self.adapter.fitness_metric)
 368         path=self.archive.root/'round_feedback'/f'{self.training_epoch:03d}.json'
 369         save_json(path,dict(header,measurements=measurements,executions=records,
 370             conditions=dict(solver_time_limit_s=self.runner.limit,workers=self.workers,
 371                 evaluation_seed_manifest=self.config['evaluation_seed_manifest'])))
 372         self.archive.add('round_feedback',dict(header,artifact=receipt(path),
 373             artifact_id=f'round_feedback_{self.training_epoch:03d}.json'))
```

原行号 375–430：

```python
 375     def run(self,manual_next=False):
 376         manual=bool(self.config.get('manual_rounds'))
 377         if manual_next and not manual:raise ValueError('next round requires manual-round mode')
 378         if manual and self.archive.of('manual_finished'):raise ValueError('manual search is frozen for final testing; cannot continue')
 379         try:
 380             target=None
 381             if manual:
 382                 count=len(self.archive.of('round_complete'));requests=self.archive.of('manual_step_requested')
 383                 target=requests[-1]['target_round'] if requests else count
 384                 if target<=count and (manual_next or not requests):
 385                     target=count+1
 386                     self.archive.add('manual_step_requested',dict(target_round=target))
 387             if not self.candidates():
 388                 source=Path(self.frozen_config['warm_start_source']).read_text(encoding='utf-8-sig')
 389                 check_source(source,require_research=self.config.get('common_start_probe',False))
 390                 self.register('warm_start',source,initialization='explicit warm start')
 391             from .relative_baseline import active
 392             if active(self.config) and not self.training_epoch:
 393                 self.rows=self.prepare_training_rows(self.rows)
 394             while len(self.archive.of('round_complete'))<(target if manual else self.config['max_iterations']):
 395                 if self.config.get('agent_task_runtime_v2') and (self.archive.root/'pause.request').exists():
 396                     raise TaskPaused('pause requested before starting the next search action')
 397                 round_number=len(self.archive.of('round_complete'))+1
 398                 if self.config.get('measured_research_loop_v1') and self.phase()=='round_complete':
 399                     self.close_round();continue
 400                 if self.training_epoch!=round_number or not self.best(): self.prepare_round()
 401                 elif self.phase()=='algorithm': self.prepare_round()
 402                 pending_close=any(a.get('round')==round_number and a['action']=='advance_round'
 403                                   for a in self.archive.of('action_complete'))
 404                 if pending_close:self.close_round();continue
 405                 step='step_'+str(len(self.archive.of('action_complete')))
 406                 payload=self.state();payload['tool_observations']=self.archive.of('tool_result')[-2:]
 407                 decision=self.request('planner',payload,step+':planner')
 408                 self.update_experience(decision.get('previous_event_update',[]))
 409                 action=decision['action']
 410                 if action=='advance_round':
 411                     self.archive.add('action_complete',dict(step=step,action=action,round=round_number,
 412                         active_parent=self.best()['candidate_id']))
 413                     self.close_round();continue
 414                 if action=='revise':self.package(decision,step)
 415                 else:self.tool(decision,step)
 416                 self.archive.add('action_complete',dict(step=step,action=action,round=round_number,
 417                     active_parent=self.best()['candidate_id'] if self.best() else None))
 418             if manual:
 419                 self.save_manual_round()
 420                 return self.export('paused','requested round completed; awaiting user next or finish command')
 421             return self.export('finished','configured alternating rounds completed')
 422         except (TaskPaused,TaskBlocked) as error:
 423             status='paused' if isinstance(error,TaskPaused) else 'blocked'
 424             self.archive.add(status,dict(reason=str(error),round=self.training_epoch))
 425             return self.export(status,str(error))
 426         except ReferencePending as error:
 427             self.archive.add('reference_waiting',dict(error=str(error),pending_round=len(self.archive.of('round_complete'))+1))
 428             return self.export('waiting_reference',str(error))
 429         except Exception as error:
 430             self.archive.add('failure',dict(error=type(error).__name__+': '+str(error),round=self.training_epoch))
```

## E05 · `0921/cef/integrated_data.py`

SHA-256: `ef787f9a79f2449f81ee851fe19b46be6d633614c07c92967c1b887328c582a2`

原行号 220–329：

```python
 220     def __call__(self, engine, round_number, parent):
 221         root=engine.archive.root.parent/'rounds'/f'{round_number:03d}'/'data'
 222         root.mkdir(parents=True,exist_ok=True);archive=Archive(root)
 223         initial=engine.frozen_config['data_manifest']
 224         previous=engine.archive.of('data_round_complete')
 225         previous=[r for r in previous if r['round']<round_number]
 226         binding=previous[-1]['manifest'] if previous else initial['supplement_manifest']
 227         if file_hash(binding['path'])!=binding['sha256']:raise ValueError('previous supplement manifest changed')
 228         old=load_json(binding['path']);old_rows=old['train']
 229         settings=copy.deepcopy(self.settings)
 230         protocol=PROTOCOL if active(engine.config) else SUPPLEMENT_PROTOCOL
 231         if active(engine.config):
 232             settings['training_protocol']=PROTOCOL
 233             old_rows=engine.prepare_training_rows(old_rows,seed=next(iter(engine.config['evaluation_seed_manifest'].values())))
 234         if engine.config.get('data_discrimination_v1'):settings['paired_data_v1']=True
 235         seed=next(iter(engine.frozen_config['evaluation_seed_manifest'].values()))
 236         header=dict(round=round_number,parent_hash=parent['source_hash'],previous_manifest=binding,
 237                     settings=settings,protocol='integrated_feedback_v1')
 238         save_json(root/'stage.json',header)
 239         if not any(r['round']==round_number for r in engine.archive.of('data_round_start')):
 240             engine.archive.add('data_round_start',dict(round=round_number,parent_hash=parent['source_hash'],path=str(root),previous_manifest=binding))
 241         if (root/'result.json').is_file():
 242             result=load_json(root/'result.json')
 243             selected_binding=receipt(result['supplement_manifest'])
 244             if selected_binding!=result['manifest']:raise ValueError('completed selected manifest changed')
 245             selected=load_json(selected_binding['path']);validate_rows(selected['train'])
 246         else:
 247             # Includes original64 once. Later rounds normally reuse all old observations.
 248             original=initial['train'][:64] if not engine.config.get('diagnostic_run') else [r for r in initial['train'] if r.get('training_group')!='supplement']
 249             if active(engine.config):original=engine.prepare_training_rows(original)
 250             records=engine.measure_rows(parent['candidate_id'],original+old_rows,f'data_round_{round_number}:old')
 251             old_records=[r for r in records if r['instance_id'] in {v['id'] for v in old_rows}]
 252             old_report=data_report(old_rows,old_records,parent['source_hash'],engine.runner.limit,seed)
 253             if not old_report['valid']:raise RuntimeError('current champion invalid on retained data')
 254             save_json(root/'old_evaluation.json',old_report)
 255             rules=rules_from_manifest(old)
 256             payload=dict(task='Design supplemental Euclidean TSP generators for the current complete solver',
 257                 interface_version='integrated_feedback_v1',global_round=round_number,
 258                 global_total_rounds=engine.config['max_iterations'],
 259                 n_cities=settings['n_cities'],instances=settings['instances'],
 260                 instance_seeds=design_seeds(settings['data_seed'],settings['instances']),
 261                 calibration_solver=engine.archive.read_source(parent['source_hash']),
 262                 calibration_source_hash=parent['source_hash'],solver_seconds=engine.runner.limit,solver_seed=seed,
 263                 current_rules=rules,previous_results=[render_data_report(old_report)],
 264                 recent_data_selections=[r['selection'] for r in previous[-2:] if r.get('selection')],
 265                 objective='Increase measured mean reference-gap percentage against this current solver.',
 266                 generator_interface='rules: [{name, source, parameters, weight, n_cities?}]; optional n_cities chooses each rule size (integer >=3); omitted uses the configured default. source defines generate(n_cities, seed, parameters) -> coordinates',
 267                 dispatch='The host chooses a rule using a separate fixed seeded stream and records its executed version for each case.')
 268             if active(engine.config):
 269                 from .relative_baseline import validate_coverage
 270                 try:validate_coverage(old_rows,settings['n_cities']);old_covers_scope=True
 271                 except ValueError:old_covers_scope=False
 272                 payload.update(retained_data_covers_target_scope=old_covers_scope,
 273                     target_city_counts=[100,500,1000],training_protocol=PROTOCOL,objective='Design 64 challenges with actual coverage of 100/500/1000 cities; choose proportions and geometry. Compare complete programs using measured legal lengths and fixed-baseline relative scores; no optimality proof prerequisite.')
 274             if engine.config.get('measured_research_loop_v1'):
 275                 payload['previous_round_feedback']=engine.archive.of('round_feedback')[-1] if engine.archive.of('round_feedback') else None
 276             if engine.config.get('exploration_efficiency_v1'):
 277                 observations={r['key']:r for r in engine.shared_measurements.archive.of('observation')}
 278                 contracts=[observations[r['observation_id']]['identity']['contract'] for r in old_records]
 279                 uniform=bool(contracts) and all(canonical(c)==canonical(contracts[0]) for c in contracts)
 280                 payload['calibration_conditions']=contracts[0] if uniform else None
 281                 payload['calibration_conditions_uniform']=uniform
 282             paired=bool(engine.config.get('data_discrimination_v1'))
 283             old_pair=None;data_program=None
 284             if paired:
 285                 from .paired_data import comparison_sources,measure_rules
 286                 from .research_policy import bind_program
 287                 data_program=bind_program(engine,root/'agent_task',kind='data',epoch=round_number)
 288                 sources=comparison_sources(engine,parent,data_program)
 289                 payload.update(comparison_sources=sources,
 290                     comparison_programs=[dict(source_id='source:'+h,source_hash=h,
 291                         role='current' if i==0 else 'historical_witness') for i,h in enumerate(sources)],
 292                     objective='Expose measured complete-program tradeoffs; difficulty alone does not choose data.')
 293                 if len(sources)==2:
 294                     old_pair=measure_rules(engine,rules,dispatch(rules,payload['instance_seeds']),
 295                         list(range(len(payload['instance_seeds']))),root,settings,sources,[seed])
 296                     payload['previous_pair_report']=old_pair
 297                     save_json(root/'old_pair.json',old_pair)
 298             save_json(root/'model_input.json',payload)
 299             proposal_path=root/'proposal.json'
 300             if proposal_path.is_file():proposal=load_json(proposal_path)
 301             else:
 302                 saved_responses=archive.of('data_model_response')
 303                 if saved_responses:proposal=saved_responses[-1]['response']
 304                 elif paired and len(payload['comparison_sources'])<2:
 305                     proposal=dict(action='keep_current',reason='Data policy selected no distinct solver comparison; retain existing supplement.',evidence_ids=[])
 306                 elif settings.get('agent_tool_loop_v1'):
 307                     from .tool_agents import run_data_task
 308                     if not archive.of('data_model_start'):
 309                         archive.add('data_model_start',dict(payload=payload,iteration=0))
 310                     else:payload=archive.of('data_model_start')[0]['payload']
 311                     proposal=run_data_task(engine,self.model,payload,root,settings)
 312                     archive.add('data_model_response',dict(iteration=0,response=proposal,tool_session=True))
 313                 else:
 314                     starts=archive.of('data_model_start')
 315                     if starts:
 316                         responses=[]
 317                         model_archive=getattr(self.model,'archive',None)
 318                         for response in model_archive.of('provider_response') if model_archive else []:
 319                             if response.get('role')!='data_designer' or not response.get('parsed'):continue
 320                             submitted=json.loads(response['user'])
 321                             if all(submitted.get(k)==v for k,v in payload.items()):responses.append(response)
 322                         if not responses:
 323                             raise RuntimeError('unfinished Data model request; result unknown; no automatic redispatch')
 324                         proposal=responses[-1]['parsed']
 325                         archive.add('data_model_response',dict(iteration=0,response=proposal,recovered_provider_response=True))
 326                     else:
 327                         archive.add('data_model_start',dict(payload=payload,iteration=0))
 328                         if engine.config.get('console_progress'):print(f'Data Agent round {round_number} | generating rules',flush=True)
 329                         proposal=self.model.call('data_designer',payload)
```

原行号 330–441：

```python
 330                         archive.add('data_model_response',dict(iteration=0,response=proposal))
 331                 save_json(proposal_path,proposal)
 332             new_report=None;new_rows=[];new_rules=[];error=None
 333             if engine.config.get('agent_task_runtime_v2') and (engine.archive.root/'pause.request').exists():
 334                 from .tool_session import TaskPaused
 335                 raise TaskPaused('pause requested after Data task submission, before reference evaluation')
 336             keep_current=proposal.get('action')=='keep_current'
 337             if keep_current:
 338                 validate_keep_current(proposal,engine)
 339             else:
 340                 try:
 341                     new_rules=normalize_rules(proposal)
 342                     plan=dispatch(new_rules,payload['instance_seeds'])
 343                     if active(engine.config):validate_coverage(plan,settings['n_cities'])
 344                     save_json(root/'dispatch.json',plan)
 345                     preparation_root=root
 346                     if engine.config.get('measured_research_loop_v1'):
 347                         new_rules,plan,preparation_root=candidate_preparation(root,proposal,payload['instance_seeds'],settings)
 348                     by_version={r['version']:r for r in new_rules}
 349                     errors=[]
 350                     def prepare(item):
 351                         try:return self.prepare_case(preparation_root,item,by_version[item['rule_version']],settings,engine)
 352                         except (ReferencePending,CancelledError):raise
 353                         except Exception as exc:return dict(error=type(exc).__name__+': '+str(exc),id=item['id'])
 354                     if engine.config.get('console_progress'):print(f'Prepare data | 0/{len(plan)} | workers={engine.workers}',flush=True)
 355                     preparation_workers=engine.workers if active(engine.config) else settings.get('reference_workers',engine.workers)
 356                     for item,row in completed_tasks(plan,prepare,preparation_workers):
 357                         if 'error' in row:errors.append(row)
 358                         else:new_rows.append(row)
 359                         done=len(errors)+len(new_rows)
 360                         if engine.config.get('console_progress') and (done%8==0 or done==len(plan)):
 361                             print(f'Prepare data | {done}/{len(plan)} | valid={len(new_rows)} | failed={len(errors)}',flush=True)
 362                     if errors:raise ValueError(canonical(errors))
 363                     new_rows.sort(key=lambda r:r['id'])
 364                     engine.validate_private_overlap(new_rows)
 365                     if engine.selector is not None:engine.selector.validate_training(new_rows)
 366                     if not engine.config.get('diagnostic_run'):audit_training('tsp',original+new_rows,protocol)
 367                     new_records=engine.measure_rows(parent['candidate_id'],new_rows,f'data_round_{round_number}:new')
 368                     new_report=data_report(new_rows,new_records,parent['source_hash'],engine.runner.limit,seed)
 369                     if not new_report['valid']:error='current champion failed on proposed data; proposal not adopted'
 370                 except ReferencePending:raise
 371                 except (ValueError,SyntaxError,TypeError,KeyError) as exc:
 372                     error=type(exc).__name__+': '+str(exc)
 373             save_json(root/'new_evaluation.json',dict(report=new_report,error=error))
 374             score_field='mean_training_score' if active(engine.config) else 'mean_reference_gap_pct'
 375             adopted=bool(new_report and new_report['valid'] and prefer_new(old_report[score_field],new_report[score_field]))
 376             if active(engine.config) and not paired:raise ValueError('relative baseline data selection requires paired complete-program comparison')
 377             pair_decision=None
 378             if paired:
 379                 new_pair=None;old_rank=None;new_rank=None
 380                 if not keep_current and new_report and new_report['valid']:
 381                     new_pair=measure_rules(engine,new_rules,dispatch(new_rules,payload['instance_seeds']),
 382                         list(range(len(payload['instance_seeds']))),root,settings,payload['comparison_sources'],[seed])
 383                 started=time.monotonic()
 384                 try:
 385                     if old_pair and old_pair['valid']:old_rank=data_program.rank_data(old_pair,payload['recent_data_selections'])
 386                     if new_pair and new_pair['valid']:new_rank=data_program.rank_data(new_pair,payload['recent_data_selections'])
 387                 finally:engine.ledger.charge('analysis_seconds',time.monotonic()-started,phase='data_policy_rank')
 388                 adopted=bool(new_rank is not None and (old_rank is None or new_rank>old_rank))
 389                 if active(engine.config) and not payload.get('retained_data_covers_target_scope',False):
 390                     # Legacy initial data are research context, not an admissible
 391                     # substitute for this explicitly multi-size protocol.
 392                     adopted=bool(new_rank is not None and new_report and new_report['valid'])
 393                     if not adopted:
 394                         raise ValueError('no valid challenge covers declared training sizes; legacy bootstrap data are not a formal substitute')
 395                 pair_decision=dict(program_hash=data_program.source_hash,old_rank=old_rank,new_rank=new_rank,
 396                     old_pair=old_pair,new_pair=new_pair)
 397                 save_json(root/'paired_selection.json',pair_decision)
 398             selected_rows=new_rows if adopted else old_rows
 399             selected_rules=new_rules if adopted else rules
 400             selected_report=new_report if adopted else old_report
 401             save_json(root/'selected_rules.json',dict(rules=selected_rules))
 402             selection=dict(round=round_number,calibration_source_hash=parent['source_hash'],
 403                 selected='new' if adopted else 'old',old_mean_gap_pct=old_report[score_field],
 404                 new_mean_gap_pct=new_report[score_field] if new_report else None,error=error,
 405                 rule='higher measured mean gap under same current solver; ties retain old data',
 406                 old_evaluation=receipt(root/'old_evaluation.json'),new_evaluation=receipt(root/'new_evaluation.json'))
 407             if active(engine.config):
 408                 selection['old_training_score']=selection.pop('old_mean_gap_pct')
 409                 selection['new_training_score']=selection.pop('new_mean_gap_pct')
 410                 selection['old_data_covers_target_scope']=payload.get('retained_data_covers_target_scope',False)
 411             if paired:
 412                 selection.update(rule='executable data-policy rank on complete paired responses; ties retain old data',
 413                     data_program_hash=data_program.source_hash,paired_rank_old=pair_decision['old_rank'],paired_rank_new=pair_decision['new_rank'])
 414             if keep_current:selection.update(decision='keep_current',reason=proposal['reason'],evidence_ids=proposal['evidence_ids'])
 415             save_json(root/'selection.json',selection)
 416             save_json(root/'selected_evaluation.json',selected_report)
 417             selected=dict(protocol=protocol,diagnostic=bool(engine.config.get('diagnostic_run')),
 418                 train=selected_rows,rule_bundle=receipt(root/'selected_rules.json'),
 419                 evaluation_record=receipt(root/'selected_evaluation.json'),selection_record=receipt(root/'selection.json'),
 420                 calibration_solver=dict(path=parent['source_path'],sha256=parent['source_hash']))
 421             save_json(root/'supplement_manifest.json',selected)
 422             selected_binding=receipt(root/'supplement_manifest.json')
 423             save_json(root/'result.json',dict(status='finished',supplement_manifest=selected_binding['path'],manifest=selected_binding))
 424             archive.add('data_selection',selection)
 425             if engine.config.get('console_progress') and not active(engine.config):
 426                 new_display=f'{selection["new_mean_gap_pct"]:.8f}%' if selection['new_mean_gap_pct'] is not None else 'not proposed' if keep_current else 'invalid'
 427                 print(f'Data selection | {selection["selected"]} | old_gap={selection["old_mean_gap_pct"]:.8f}% | new_gap={new_display}',flush=True)
 428         if not any(r['round']==round_number for r in engine.archive.of('data_round_complete')):
 429             engine.archive.add('data_round_complete',dict(round=round_number,parent_hash=parent['source_hash'],
 430                 manifest=selected_binding,evaluation=selected['evaluation_record'],selection=load_json(root/'selection.json')))
 431         base=copy.deepcopy(initial)
 432         if active(engine.config):
 433             original_rows=[r for r in initial['train'] if r.get('training_group')!='supplement']
 434             base['train']=engine.prepare_training_rows(original_rows)
 435         if engine.config.get('diagnostic_run'):
 436             base['train']=([r for r in base['train'] if r.get('training_group')!='supplement'])+selected['train']
 437             base.update(supplement_manifest=selected_binding,training_protocol=protocol)
 438             return base
 439         base['train']=base['train'][:64]
 440         for key in ('training_protocol','supplement_manifest','audit'):base.pop(key,None)
 441         return bind_supplement(base,selected_binding['path'])
```

## E06 · `0921/cef/paired_data.py`

SHA-256: `5a7396bb09abca84172dcc66e61b8792f5ad6ccb23354b44670371f4d53ec27f`

原行号 17–61：

```python
  17 def paired_summary(rows,sources):
  18     a,b=sources
  19     valid=bool(rows) and all(all(isinstance(r['objectives'].get(s),(int,float)) and
  20         math.isfinite(r['objectives'][s]) and r['objectives'][s]>0 for s in sources) for r in rows)
  21     if not valid:return dict(valid=False,directions=0,mean_abs_log_ratio=None,cases=rows)
  22     by_id={}
  23     for r in rows:by_id.setdefault(r['id'],[]).append(math.log(r['objectives'][a]/r['objectives'][b]))
  24     unstable=sum(any(m< -1e-12 for m in values) and any(m>1e-12 for m in values) for values in by_id.values())
  25     margins=[statistics.fmean(values) for values in by_id.values()
  26         if not (any(m< -1e-12 for m in values) and any(m>1e-12 for m in values))]
  27     left=sum(m < -1e-12 for m in margins);right=sum(m > 1e-12 for m in margins)
  28     return dict(valid=True,directions=int(left>0)+int(right>0),a_better=left,b_better=right,
  29         ties=len(margins)-left-right,unstable_instances=unstable,
  30         mean_abs_log_ratio=statistics.fmean(abs(m) for m in margins) if margins else 0.,
  31         sources=sources,cases=rows,metric='paired_log_length_ratio',
  32         scope='Observed complete-program differences, not optimality gap or component attribution')
  33 
  34 
  35 def comparison_sources(engine,parent,program=None):
  36     different=[c for c in engine.candidates().values() if c['source_hash']!=parent['source_hash']
  37         and any(m['candidate_id']==c['candidate_id'] and m['valid'] for m in engine.archive.of('measurement'))]
  38     if engine.config.get('training_protocol')=='relative_baseline_dynamic_v1':
  39         from .config import file_hash
  40         for binding in engine.config.get('historical_comparison_sources',[]):
  41             if file_hash(binding['path'])!=binding['sha256']:raise ValueError('historical comparison source changed')
  42             source=Path(binding['path']).read_text(encoding='utf-8-sig')
  43             h=engine.archive.source(source)
  44             if h!=parent['source_hash'] and all(c['source_hash']!=h for c in different):
  45                 different.append(dict(candidate_id='lineage_source:'+h,source_hash=h,
  46                     source_origin='explicit historical code only; scores not imported'))
  47     if program is not None:
  48         from .research_policy import ResearchProgramError
  49         started=time.monotonic()
  50         try:chosen=program.invoke('select_sources',parent['source_hash'],different,engine.archive.of('data_round_complete'))
  51         finally:engine.ledger.charge('analysis_seconds',time.monotonic()-started,phase='data_policy_source_selection')
  52         allowed={c['source_hash'] for c in different}
  53         if chosen==[]:return []
  54         if (not isinstance(chosen,list) or len(chosen)!=2 or chosen[0]!=parent['source_hash']
  55                 or chosen[1] not in allowed):raise ResearchProgramError('select_sources must return current plus a distinct measured source, or []')
  56         return chosen
  57     if not different:return []
  58     witness=different[-1]
  59     return [parent['source_hash'],witness['source_hash']]
  60 
  61 
```

## E07 · `0921/data_research_strategies/sources/594b566d2fa0bd7ba876d84a1179721b87acc0979abe4bd7b9a06a1f28f4bb63.py`

SHA-256: `594b566d2fa0bd7ba876d84a1179721b87acc0979abe4bd7b9a06a1f28f4bb63`

原行号 1–22：

```python
   1 def prepare_task(role, payload, materials, history):
   2     return {"context": {"previous_research": history}, "materials": {}}
   3 
   4 def plan_experiments(request, history):
   5     # The caller has already chosen these experiments; no extra model callback.
   6     return request["jobs"]
   7 
   8 def finish_task(role, submission, history):
   9     decision = submission
  10     return {"role": role, "candidate_source_id": decision.get("candidate_source_id"),
  11             "open_questions": decision.get("open_questions", []),
  12             "issue": decision.get("issue")}
  13 
  14 
  15 def rank_data(report, history):
  16     if not report.get("valid"):
  17         return None
  18     return [report["directions"], report["mean_abs_log_ratio"]]
  19 
  20 def select_sources(current_source, candidates, history):
  21     different = [c["source_hash"] for c in candidates if c["source_hash"] != current_source]
  22     return [current_source, different[-1]] if different else []
```

## E08 · `0921/cef/tool_agents.py`

SHA-256: `da4b4b12d4be8d336eff0a890c58a534d54696eb486495f0554a3236adb5fc94`

原行号 89–102：

```python
  89 def _run(engine,model,role,payload,root,artifacts,submit,summary,settings=None,data_context=None):
  90     settings=settings or engine.config
  91     v2=bool(engine.config.get('agent_task_runtime_v2'))
  92     efficient=bool(engine.config.get('exploration_efficiency_v1'))
  93     program=None;prepared={}
  94     algorithm_program=(engine.config.get('research_policy_registry') or engine.config.get('research_policy_source')) and role in ('planner','editor','research_improver')
  95     data_program=(engine.config.get('data_policy_registry') or engine.config.get('data_policy_source')) and role in ('data_designer','data_research_improver')
  96     if algorithm_program or data_program:
  97         if not v2:raise ValueError('executable research programs require runtime v2')
  98         from .research_policy import prepare_program_task
  99         program,prepared,artifacts=prepare_program_task(engine,root,role,payload,artifacts)
 100         summary=dict(summary,research_program=dict(source_hash=program.source_hash,context=prepared.get('context',{})))
 101     frozen=copy.deepcopy(artifacts)
 102     task_payload=copy.deepcopy(payload)
```

原行号 128–156：

```python
 128     task=TaskTools(root,frozen,lambda path:submit(path,task) if efficient and data_context is not None else submit(path),
 129         timeout_s=settings.get('tool_timeout_s',10),runtime_v2=v2)
 130     if v2:
 131         from .task_experiments import TaskExperiments
 132         experiments=TaskExperiments(engine,task,data_context=data_context)
 133         task.experiment=experiments.run
 134         task.enable_research(experiments)
 135         if data_context is not None:
 136             task.enable_data_measurement(experiments.measure_data_candidate)
 137         if efficient:
 138             task.enable_efficiency(role)
 139             task.experiment_batch=experiments.run_batch
 140     if program:
 141         from .research_policy import PLAN_SCHEMA
 142         task.schemas.append(copy.deepcopy(PLAN_SCHEMA))
 143     if engine.config.get('data_discrimination_v1') and data_context is not None:
 144         tool=next(t['function'] for t in task.schemas if t['function']['name']=='measure_data_candidate')
 145         tool['description']=('Compare two measured complete solvers on identical generated fixed-plan instances. '
 146             'No optimal reference is computed. Returns raw lengths, both winning directions, errors and evidence. '
 147             'Optional solver_seeds explicitly repeats the comparison. Subsets do not establish full-plan quality.')
 148         tool['parameters']['properties']['solver_seeds']={'type':'array','items':{'type':'integer'},'minItems':1,'uniqueItems':True}
 149     workflow=bool(engine.config.get('research_workflow_tools_v1'))
 150     if workflow:
 151         from .workflow_tools import enable_workflow_tools,tool_observation
 152         enable_workflow_tools(engine,task,role)
 153         if data_context is not None:
 154             measured=next(s['function'] for s in task.schemas if s['function']['name']=='measure_data_candidate')
 155             measured['parameters']['properties']['rules']={'type':'array','minItems':1,'items':{
 156                 'type':'object','properties':{'name':{'type':'string'},'source_artifact':{'type':'string'},
```

原行号 331–450：

```python
 331 def validate_algorithm_submission(engine,role,payload,value):
 332     """Same host validation for live submissions and explicit offline recovery."""
 333     if not isinstance(value,dict):raise ValueError('submission must be a JSON object')
 334     if role=='planner':
 335         if engine.config.get('research_workflow_tools_v1') and any(k.startswith('prepared_package_') for k in value):
 336             raise ValueError('prepared_package must be a complete package object; submit_solver_candidate accepts the implemented source_id and actual package edits')
 337         if value.get('prepared_package') is not None:
 338             parent=engine.candidates().get(value.get('parent_or_target_id'))
 339             package=value['prepared_package']
 340             if not isinstance(package,dict):raise ValueError('prepared_package must be a complete package object')
 341             if not parent or package.get('parent_id')!=value['parent_or_target_id'] or package.get('parent_hash')!=parent['source_hash']:raise ValueError('prepared package parent mismatch')
 342             if engine.config.get('research_workflow_tools_v1'):
 343                 validate_algorithm_submission(engine,'editor',dict(parent_id=parent['candidate_id'],
 344                     parent_hash=parent['source_hash'],parent_code=engine.archive.read_source(parent['source_hash']),
 345                     edit_count=value.get('edit_count')),package)
 346                 if value.get('candidate_source_id') and compose(engine.archive.read_source(parent['source_hash']),package)['PAB']!=_registered_source(engine,value['candidate_source_id']):
 347                     raise ValueError('prepared package edits do not reproduce candidate_source_id')
 348             if len(package.get('edits',[]))!=value.get('edit_count'):raise ValueError('prepared package edit count mismatch')
 349             if not package.get('issue') or not isinstance(package.get('evidence_ids'),list) or not set(package['evidence_ids'])<=engine.known_evidence_ids():raise ValueError('prepared package evidence invalid')
 350             check_source(compose(engine.archive.read_source(parent['source_hash']),package)['PAB'],require_research=bool(engine.research))
 351         if value.get('candidate_source_id'):
 352             check_source(_registered_source(engine,value['candidate_source_id']),require_research=bool(engine.research))
 353         validate_planner(value,engine.config,engine.action_context())
 354         _validate_evidence(engine, value.get('evidence_ids', []), 'evidence_ids')
 355         for update in value.get('previous_event_update',[]):
 356             if update.get('card_id') not in {r['card_id'] for r in engine.experiences.cards()}:
 357                 raise ValueError('unknown experience card')
 358             _validate_evidence(engine, update.get('evidence_ids', []), 'previous_event_update.evidence_ids')
 359     else:
 360         if not isinstance(value.get('package_id'),str) or not value['package_id'].strip():
 361             raise SubmissionValidationError('package.package_id', value.get('package_id'), 'must be a nonempty string')
 362         if value.get('parent_id')!=payload['parent_id'] or value.get('parent_hash')!=payload['parent_hash']:
 363             raise SubmissionValidationError('package.parent_id/parent_hash', [value.get('parent_id'),value.get('parent_hash')], 'must match the fixed parent')
 364         edits=value.get('edits')
 365         if not isinstance(edits,list) or len(edits)!=payload['edit_count'] or not all(isinstance(e,dict) for e in edits):
 366             raise SubmissionValidationError('package.edits', edits, 'must contain the fixed number of edit objects')
 367         if [e.get('edit_id') for e in edits]!=['A','B']:
 368             raise SubmissionValidationError('package.edits.edit_id', [e.get('edit_id') for e in edits], 'complete PAB requires edits A and B in order')
 369         spans=[]
 370         for index, edit in enumerate(edits):
 371             replacements=edit.get('exact_replacements')
 372             if not isinstance(replacements,list) or not replacements or not all(isinstance(r,dict) and
 373                 isinstance(r.get('old'),str) and isinstance(r.get('new'),str) for r in replacements):
 374                 raise SubmissionValidationError('package.edits['+str(index)+'].exact_replacements', replacements, 'requires nonempty string old/new replacement objects')
 375             for ri, replacement in enumerate(replacements):
 376                 old=replacement['old']
 377                 field='package.edits['+str(index)+'].exact_replacements['+str(ri)+'].old'
 378                 if not old or payload['parent_code'].count(old)!=1:
 379                     raise SubmissionValidationError(field, old, 'anchor must occur exactly once in the fixed parent source',
 380                         occurrences=payload['parent_code'].count(old))
 381                 start=payload['parent_code'].index(old);end=start+len(old)
 382                 if any(start<b and a<end for a,b in spans):
 383                     raise SubmissionValidationError(field, old, 'replacement overlaps another edit anchor')
 384                 spans.append((start,end))
 385         if not isinstance(value.get('issue'),str) or not value['issue'].strip():
 386             raise SubmissionValidationError('package.issue',value.get('issue'),'must state the research issue')
 387         _validate_evidence(engine, value['evidence_ids'], 'package.evidence_ids')
 388         if not isinstance(value.get('joint_reason'), str) or not value['joint_reason'].strip():
 389             raise SubmissionValidationError('package.joint_reason', value.get('joint_reason'), 'must explain why the actual A+B edits belong together')
 390         for index, edit in enumerate(edits):
 391             for field in ('purpose', 'prediction'):
 392                 if not isinstance(edit.get(field), str) or not edit[field].strip():
 393                     raise SubmissionValidationError('package.edits['+str(index)+'].'+field, edit.get(field), 'must be a nonempty Agent-authored research statement')
 394         variants=compose(payload['parent_code'],value)
 395         check_source(variants['PAB'],require_research=bool(engine.research))
 396     return dict(accepted=True,value=value)
 397 
 398 
 399 def run_algorithm_task(engine,model,role,payload,call_id):
 400     if role not in ('planner','editor'):raise ValueError('unknown algorithm task role')
 401     artifacts=_training_materials(engine)
 402     source=payload.get('parent_code',payload.get('current_program'))
 403     if source is not None:artifacts['parent.py']=binding(source)
 404     handoff=payload.get('decision',{}).get('candidate_source_id')
 405     if handoff:
 406         if not isinstance(handoff,str) or not handoff.startswith('source:'):raise ValueError('candidate_source_id must be immutable source ID')
 407         artifacts['proposed_candidate.py']=binding(engine.archive.read_source(handoff.split(':',1)[1]))
 408     # Material content is accessible through tools, not repeated in every prompt.
 409     summary={k:payload[k] for k in ('alternating','active_parent','global_best','parent_id','parent_hash',
 410         'edit_count','decision','training_group_scores','action_context','fitness_metric','previous_round_feedback') if k in payload}
 411     if handoff:summary['candidate_handoff']=dict(source_artifact='proposed_candidate.py',source_id=handoff,remaining_questions=payload.get('decision',{}).get('open_questions',[]))
 412     summary['goal']='Select next algorithm-design action' if role=='planner' else 'Implement the submitted two-intent complete PAB modification'
 413     root=engine.archive.root/'agent_tasks'/call_id.replace(':','_')
 414     def submit(path):
 415         value=json.loads(path.read_text(encoding='utf-8'))
 416         return validate_algorithm_submission(engine,role,payload,value)
 417     return _run(engine,model,role,payload,root,artifacts,submit,summary)
 418 
 419 
 420 def run_data_task(engine,model,payload,root,settings):
 421     from .integrated_data import save_json
 422     root=Path(root)
 423     artifacts=_training_materials(engine)
 424     artifacts['parent.py']=binding(payload['calibration_solver'])
 425     for i,rule in enumerate(payload.get('current_rules',[])):
 426         artifacts[f'generator_{i}.py']=binding(rule['source'])
 427     summary={k:payload[k] for k in ('n_cities','instances','instance_seeds','global_round',
 428         'global_total_rounds','previous_results','recent_data_selections','objective','solver_seconds','solver_seed','previous_round_feedback') if k in payload}
 429     for key in ('comparison_sources','comparison_programs','previous_pair_report','retained_data_covers_target_scope'):
 430         if key in payload:summary[key]=payload[key]
 431     summary['current_rules']=[{k:v for k,v in r.items() if k!='source'} for r in payload.get('current_rules',[])]
 432     summary['city_count_policy']=dict(default_n_cities=payload['n_cities'],
 433         rule_override='n_cities',minimum=3,mixed_sizes=True)
 434     summary['fitness_metric']=engine.adapter.fitness_metric
 435     from .relative_baseline import active, TARGET_SIZES, validate_coverage
 436     if active(engine.config):
 437         summary['training_city_counts']=list(TARGET_SIZES)
 438         summary['city_count_policy']['required_dispatched_sizes']=list(TARGET_SIZES)
 439     summary['goal']=payload.get('task','Deliver a complete reproducible supplemental-generator proposal; investigate actual measured weaknesses as useful.')
 440     def submit(path,tools=None):
 441         value=json.loads(path.read_text(encoding='utf-8'))
 442         if not isinstance(value,dict):raise ValueError('proposal must be a JSON object')
 443         if engine.config.get('exploration_efficiency_v1'):
 444             if value.get('action')=='keep_current':
 445                 if active(engine.config) and not payload.get('retained_data_covers_target_scope',True):
 446                     raise ValueError('retained bootstrap data do not cover the declared training sizes; submit a covering generator proposal')
 447                 from .integrated_data import validate_keep_current
 448                 validate_keep_current(value,engine)
 449                 return dict(accepted=True,value=value)
 450             value=tools.resolve_data_proposal(value)
```

## E09 · `0921/cef/tool_session.py`

SHA-256: `5338395ece99e684f6f9acb951924bd935aed851b5289c810e6d7a12581560a9`

原行号 302–320：

```python
 302                     'external condition prevents proceeding.')))
 303                 if not any(r['turn']==turn for r in self.archive.of('delivery_check_failed')):
 304                     self.archive.add('delivery_check_failed',dict(turn=turn,submitted=False))
 305                 self.archive.add('messages',copy.deepcopy(self.messages))
 306                 self._manage_context(reply,turn,previous_bytes,set())
 307                 return None,False
 308             self._fail('model stopped without submit_candidate')
 309         if not isinstance(calls, list):
 310             self._fail('invalid tool_calls')
 311         ids = [c.get('id') for c in calls if isinstance(c, dict)]
 312         previous_ids = {m['tool_call_id'] for m in self.messages if m.get('role') == 'tool'}
 313         if len(ids) != len(calls) or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids) or previous_ids.intersection(ids):
 314             self._fail('invalid or reused tool call IDs')
 315         for index, call in enumerate(calls):
 316             function = call.get('function')
 317             if isinstance(function, dict) and function.get('name') == 'submit_candidate' and index != len(calls)-1:
 318                 self._fail('submit_candidate must be the last call in its assistant response')
 319         self.messages.append(copy.deepcopy(message))
 320         self.archive.add('messages', copy.deepcopy(self.messages))
```

原行号 346–370：

```python
 346                     args = json.loads(function['arguments'])
 347                     if not isinstance(args, dict):
 348                         raise ValueError('tool arguments must be a JSON object')
 349                     canonical(args)
 350                     result = self.dispatch(name, args)
 351                     canonical(result)
 352                 except (ValueError, TypeError, KeyError) as error:
 353                     result = dict(error=dict(type=type(error).__name__, message=str(error)))
 354                 record = dict(turn=turn, call_id=call_id, call=call, result=result)
 355                 self.archive.add('tool_completed', record)
 356                 completed[call_id] = record
 357             observation=self.observation_formatter(name,result) if self.observation_formatter else result
 358             self.messages.append(dict(role='tool', tool_call_id=call_id, content=canonical(observation)))
 359             self.archive.add('messages', copy.deepcopy(self.messages))
 360             if name in self.completion_tools and isinstance(result,dict) and result.get('task_completion',{}).get('accepted') is True:
 361                 automatic=dict(call_id=call_id,value=result['task_completion']['value'],completion_kind='verified_goal')
 362             if name == 'submit_candidate' and isinstance(result, dict) and result.get('accepted') is True:
 363                 if 'value' not in result:
 364                     self._fail('accepted submission missing host validated value')
 365                 self.archive.add('submitted', dict(call_id=call_id, value=result['value']))
 366                 return result['value'], True
 367             if self.runtime_v2 and name=='report_blocker' and result.get('blocked'):
 368                 self.archive.add('blocked',result)
 369                 raise TaskBlocked(result['reason'])
 370         if automatic is not None:
```

## E10 · `0921/cef/engine.py`

SHA-256: `f96197226b82c09642497f371975a56f6b52f282a31ac2c2d375efe58fc7a381`

原行号 202–237：

```python
 202     def evaluate(self,variants,reservation,measure_id):
 203         """Rotate version submission; aggregate only after all paired cases finish."""
 204         completed={r['execution_id']:r for r in self.archive.of('execution')}
 205         def jobs():
 206             for index,row in enumerate(self.rows):
 207                 order=list(variants)
 208                 order=order[index%len(order):]+order[:index%len(order)]
 209                 for label in order:
 210                     cid=variants[label]; eid=f'{measure_id}:{label}:{row["id"]}'
 211                     if eid not in completed: yield cid,row,eid,order
 212         total=len(variants)*len(self.rows)
 213         done=sum(f'{measure_id}:{label}:{r["id"]}' in completed for label in variants for r in self.rows)
 214         if self.config.get('console_progress'): print(f'Evaluate {measure_id} | {done}/{total} | workers={self.workers}',flush=True)
 215         for rec in self.execute_batch(jobs(),reservation):
 216             completed[rec['execution_id']]=rec; done+=1
 217             if self.config.get('console_progress') and (done%8==0 or done==total):
 218                 print(f'Evaluate {measure_id} | {done}/{total} | workers={self.workers}',flush=True)
 219         scores={}; records={}
 220         for label,cid in variants.items():
 221             rows=[completed[f'{measure_id}:{label}:{r["id"]}'] for r in self.rows]
 222             if self.shared_measurements is not None and self.research:
 223                 for row,record in zip(self.rows,rows):self.research.capture(cid,row,record)
 224             valid=all(r['valid'] for r in rows)
 225             fitness=statistics.fmean(r['fitness'] for r in rows) if valid else None
 226             mid=f'{measure_id}:{label}'
 227             group_scores={}
 228             if self.augmented:
 229                 group_scores={g:statistics.fmean(r['fitness'] for r in rows if r['training_group']==g) if valid else None
 230                               for g in ('original','supplement')}
 231             if not any(m['measurement_id']==mid for m in self.archive.of('measurement')):
 232                 extra={'training_group_scores':group_scores} if self.augmented else {}
 233                 self.archive.add('measurement',dict(measurement_id=mid,candidate_id=cid,valid=valid,fitness=fitness,execution_ids=[r['execution_id'] for r in rows],config_hash=self.eval_hash,**extra))
 234             scores[label]=fitness; records[label]=rows
 235             if valid and self.selector is not None:self.selector.observe(cid)
 236         return scores,records
 237 
```

原行号 302–334：

```python
 302     def request(self,role,payload,id,*,allow_schema_repair=True):
 303         done=[r for r in self.archive.of('model_response') if r['call_id']==id]
 304         if done: return done[0]['response']
 305         raw=[r for r in self.archive.of('model_raw_response') if r['call_id']==id]
 306         started=any(r['call_id']==id for r in self.archive.of('model_start'))
 307         native=not raw and self.config.get('agent_tool_loop_v1') and role in ('planner','editor')
 308         if started and not raw and not native:
 309             raise RuntimeError('infrastructure: interrupted model request; usage/outcome unknown, no automatic duplicate request')
 310         if started and not raw and native:
 311             # Resume against the original task input, not a newly assembled
 312             # state containing changed accounting or provider-event counts.
 313             payload=next(r['payload'] for r in self.archive.of('model_start') if r['call_id']==id)
 314         if raw: response=raw[0]['response']
 315         else:
 316             if self.config.get('console_progress'): print(f'{role.title()} | {id}',flush=True)
 317             if not started:self.archive.add('model_start',dict(call_id=id,role=role,payload=payload))
 318             if native:
 319                 from .tool_agents import run_algorithm_task
 320                 response=run_algorithm_task(self,self.model,role,payload,id)
 321             else:response=self.model.call(role,payload)
 322             self.archive.add('model_raw_response',dict(call_id=id,role=role,response=response))
 323         if role=='planner':
 324             try: validate_planner(response,self.config,self.action_context())
 325             except ValueError as error:
 326                 if not any(r['call_id']==id for r in self.archive.of('model_validation_failure')):
 327                     self.archive.add('model_validation_failure',dict(call_id=id,response=response,error=str(error)))
 328                 if not allow_schema_repair: raise
 329                 repair=dict(payload,protocol_error=str(error),previous_response=response,action_context=self.visible_action_context(),
 330                     repair_instruction='Return the complete corrected Planner JSON object. Explicitly supply every action-specific field, especially integer edit_count for revise. Do not invent evaluations or evidence. This is a recorded protocol repair, not a new experiment.')
 331                 response=self.request(role,repair,id+':schema_repair',allow_schema_repair=False)
 332         self.archive.add('model_response',dict(call_id=id,role=role,response=response))
 333         return response
 334 
```

原行号 412–481：

```python
 412     def package(self,decision,step):
 413         cid=decision['parent_or_target_id']; parent=self.candidates().get(cid)
 414         if not parent or not (parent['eligibility'] or (self.joint_only and cid=='seed')): raise ValueError('parent must be a legal historical candidate or explicit unmeasured bootstrap')
 415         count=decision.get('edit_count')
 416         if count not in (1,2) or (self.config['mode']=='B0' and count!=1): raise ValueError('invalid edit_count for mode')
 417         if self.joint_only and count!=2: raise ValueError('joint_only requires edit_count=2')
 418         cases=(1 if self.joint_only else 2 if count==1 else 4)*len(self.rows)
 419         if step not in self.ledger.reservations(): self.ledger.reserve(step,cases)
 420         before=self.best()
 421         try:
 422             saved=[r for r in self.archive.of('package') if r['step']==step]
 423             if saved: package=saved[0]['package']
 424             else:
 425                 payload=self.editor_context(cid,decision,count)
 426                 if self.config['mode']=='B1': payload={k:v for k,v in payload.items() if k not in ('contrasts','experiences','decision')}
 427                 package=decision['prepared_package'] if decision.get('prepared_package') is not None else self.request('editor',payload,step+':editor')
 428                 for attempt in range(2):
 429                     try:
 430                         if package['parent_id']!=cid or len(package['edits'])!=count: raise ValueError('editor changed parent/count')
 431                         variants=compose(payload['parent_code'],package)
 432                         if not package.get('issue') or not isinstance(package.get('evidence_ids'),list): raise ValueError('package metadata missing')
 433                         if not set(package['evidence_ids'])<=self.known_evidence_ids(): raise ValueError('editor cites unknown evidence')
 434                         if self.research: check_source(variants['PAB'],require_research=True)
 435                         break
 436                     except (ValueError,KeyError,TypeError) as e:
 437                         self.archive.add('package_failure',dict(step=step,attempt=attempt,package=package,error=str(e)))
 438                         if attempt: raise
 439                         package=self.request('editor',dict(payload,repair_error=str(e),previous_package=package,require_new_package_id=True),step+':repair')
 440                 self.archive.add('package',dict(step=step,package=package))
 441             variants=compose(self.archive.read_source(parent['source_hash']),package)
 442             ids={} if self.joint_only else {'P':cid}
 443             for label,text in variants.items():
 444                 if label=='P': continue
 445                 if self.joint_only and label!='PAB': continue
 446                 id=step+':'+label; self.register(id,text,cid,package_id=package['package_id'],variant=label); ids[label]=id
 447             if self.config.get('agent_task_runtime_v2') and (self.archive.root/'pause.request').exists():
 448                 from .tool_session import TaskPaused
 449                 raise TaskPaused('pause requested after Editor submission, before full candidate evaluation')
 450             scores,records=self.evaluate(ids,step,step)
 451             selected=self.select_eligible(ids); event_id=step+':contrast'
 452             source=self.archive.read_source(parent['source_hash'])
 453             functions=[]
 454             for n in ast.walk(ast.parse(source)):
 455                 if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)):
 456                     text=ast.get_source_segment(source,n) or ''
 457                     if any(r['old'] in text for e in package['edits'] for r in e['exact_replacements']): functions.append(n.name)
 458             measured_contrasts={} if self.joint_only else contrast(scores)
 459             per_instance={} if self.joint_only else {row['id']:contrast({label:records[label][i]['fitness'] for label in ids}) for i,row in enumerate(self.rows)}
 460             groups={}
 461             for label,rows in records.items():
 462                 for group in sorted({r['group'] for r in rows}):
 463                     values=[r['fitness'] for r in rows if r['group']==group]
 464                     groups.setdefault(group,{})[label]=statistics.fmean(values) if all(x is not None for x in values) else None
 465             after=self.best()
 466             event=dict(event_id=event_id,package_id=package['package_id'],parent_id=cid,parent_hash=parent['source_hash'],variant_ids=ids,source_hashes={k:self.candidates()[v]['source_hash'] for k,v in ids.items()},scores=scores,contrasts=measured_contrasts,per_instance_contrasts=per_instance,groups=groups,missing_fields=['component_contrasts_not_measured'] if self.joint_only else [k for k,v in measured_contrasts.items() if v is None],selected_candidate=ids.get(selected),execution_ids=[r['execution_id'] for rows in records.values() for r in rows],tested_conditions=dict(config_hash=self.eval_hash,instances=[r['id'] for r in self.rows],seeds=self.config['evaluation_seed_manifest'],time_limit_s=self.config['solver_time_limit_s']),affected_functions=functions,cost=dict(case_runs=sum(r['started'] and not r.get('reused_observation',False) for rows in records.values() for r in rows),solve_seconds=sum(r['elapsed'] for rows in records.values() for r in rows if not r.get('reused_observation',False)),wallclock_s=sum(r['wallclock_s'] for rows in records.values() for r in rows)),prediction_observations=[dict(edit_id=e['edit_id'],prediction=e['prediction'],measured=scores.get('P'+e['edit_id'])) for e in package['edits']],global_best_updated=bool(after and (not before or after['source_hash']!=before['source_hash'])))
 467             if self.joint_only: event.update(evaluation_policy='joint_only',component_contrasts_measured=False)
 468             if self.config.get('research_policy_registry') or self.config.get('research_policy_source'):
 469                 bindings=self.archive.of('research_program_bound')
 470                 event['research_program_hash']=bindings[-1]['source_hash'] if bindings else None
 471             if self.augmented:
 472                 event['training_group_scores']={label:self.candidates()[id].get('training_group_scores') for label,id in ids.items()}
 473             event['execution_failures']={label:self.execution_failures(ids[label],rows) for label,rows in records.items()}
 474             if not any(e['event_id']==event_id for e in self.archive.of('contrast')): self.archive.add('contrast',event)
 475             if self.config['mode'] in ('CEF','B3'):
 476                 card_id=step+':card'
 477                 if not any(c['card_id']==card_id for c in self.experiences.cards()):
 478                     selected_text=variants.get(selected,source)
 479                     changes=changed_definitions(source,selected_text)
 480                     observation=event['contrasts'] if self.config['mode']=='CEF' else dict(selected_candidate=event['selected_candidate'],changed_functions=changes['functions'],changed_constants=changes['constants'],total_fitness_change=None if selected is None or scores['P'] is None else scores['P']-scores[selected])
 481                     if self.joint_only: observation=dict(scores=scores,execution_failures=event['execution_failures'],component_contrasts_measured=False)
```

## E11 · `0921/cef/terminal_selection.py`

SHA-256: `dfa75b19e7b64a69773faac33af33cf196aff830e49965451545fb2c2f757dee`

原行号 56–122：

```python
  56     def snapshot(self):
  57         e = self.engine
  58         closed = e.archive.of('round_complete')
  59         count = len(closed)
  60         requests = e.archive.of('manual_step_requested')
  61         if (not count or e.training_epoch != count or
  62                 requests and requests[-1]['target_round'] > count):
  63             raise ValueError('terminal selection requires a completed round boundary')
  64         if [r['round'] for r in closed] != list(range(1, count + 1)):
  65             raise ValueError('completed round sequence changed')
  66         epochs = e.archive.of('training_epoch')
  67         if len(epochs) != count:
  68             raise ValueError('terminal selection requires a completed round boundary')
  69         original = [self._row(r) for r in e.frozen_config['data_manifest']['train']
  70                     if r.get('training_group') != 'supplement']
  71         if not original or (not e.config.get('diagnostic_run') and len(original) != 64):
  72             raise ValueError('original64 must be retained for terminal selection')
  73         original_keys = {r['key'] for r in original}
  74         pool = {}
  75         for epoch in epochs:
  76             artifact = epoch['artifact']
  77             if file_hash(artifact['path']) != artifact['sha256']:
  78                 raise ValueError('adopted epoch artifact changed')
  79             saved = load_json(artifact['path'])
  80             if saved['round'] != epoch['round']:
  81                 raise ValueError('adopted epoch number changed')
  82             rows = saved['data_manifest']['train']
  83             for row in rows:
  84                 if row.get('training_group') != 'supplement':
  85                     continue
  86                 item = self._row(row)
  87                 if item['key'] in original_keys:
  88                     continue
  89                 if item['key'] in pool and item['reference'] != pool[item['key']]['reference']:
  90                     raise ValueError('same challenge has conflicting reference values')
  91                 pool.setdefault(item['key'], item)
  92         if not pool:
  93             raise ValueError('no distinct adopted supplemental challenges to select on')
  94         hashes = {r['evaluation_hash'] for r in epochs}
  95         valid = {r['candidate_id'] for r in e.archive.of('measurement')
  96                  if r['valid'] and r.get('config_hash') in hashes}
  97         candidates = []
  98         seen = set()
  99         for c in e.archive.of('candidate'):
 100             if c['candidate_id'] in valid and c['source_hash'] not in seen:
 101                 e.archive.read_source(c['source_hash'])
 102                 candidates.append(copy.deepcopy(c))
 103                 seen.add(c['source_hash'])
 104         if not candidates:
 105             raise ValueError('no historically valid complete candidate for terminal selection')
 106         keys = sorted(pool)
 107         seed = int(digest(canonical(dict(seed=self.spec['seed'], pool=keys))), 16)
 108         sampled = random.Random(seed).sample(keys, min(self.spec['count'], len(keys)))
 109         seeds = set(e.frozen_config['evaluation_seed_manifest'].values())
 110         if len(seeds) != 1:
 111             raise ValueError('one explicit common solver seed required')
 112         rows = original + [pool[k] for k in sampled]
 113         contract = self.measurements.contract(e)
 114         if e.config.get('measured_research_loop_v1'):
 115             contract['active_parallel_cases'] = min(e.workers, len(rows))
 116         return dict(protocol='terminal_historical_sample_v1', metric=RELATIVE_METRIC if active(e.config) else METRIC,
 117                     rounds=count, candidates=candidates, original=original,
 118                     pool_keys=keys, sample=[pool[k] for k in sampled],
 119                     sampling_seed=self.spec['seed'], requested_count=self.spec['count'],
 120                     solver_seed=next(iter(seeds)), contract=contract,
 121                     score='0.5*original_mean_relative_score+0.5*sample_mean_relative_score' if active(e.config) else '0.5*original_mean_gap_pct+0.5*sample_mean_gap_pct',
 122                     population='unique adopted supplemental instances; repeated epochs do not add weight')
```

原行号 124–177：

```python
 124     def _execute(self, candidate, rows, snapshot, allow_execute):
 125         e = self.engine
 126         source = e.archive.read_source(candidate['source_hash'])
 127         contract, seed = snapshot['contract'], snapshot['solver_seed']
 128 
 129         def jobs():
 130             for item in rows:
 131                 if allow_execute and (e.archive.root / 'pause.request').exists():
 132                     raise TaskPaused('pause requested during terminal selection; repeat --select or --finish')
 133                 yield item
 134 
 135         def work(item):
 136             # Load in the bounded worker, not an eagerly materialized matrix list.
 137             checked = self._row(item['row'])
 138             if (checked['key'], checked['reference']) != (item['key'], item['reference']):
 139                 raise ValueError('frozen terminal selection instance changed')
 140             instance = e.adapter.load(item['row'])
 141             binding={k:v for k,v in instance.items() if k!='training_baseline'} if active(e.config) else instance
 142             key = observation_key(source, binding, seed, contract)
 143             identity = dict(source_hash=candidate['source_hash'], instance_hash=digest(canonical(instance)),
 144                             seed=seed, contract=contract)
 145             if not allow_execute and not any(r['key'] == key for r in self.measurements.archive.of('observation')):
 146                 raise ValueError('terminal selection observation missing; cannot verify frozen export')
 147 
 148             def execute():
 149                 def launched():
 150                     self.archive.add('execution_start', dict(key=key, source_hash=candidate['source_hash'], instance_key=item['key']))
 151                     e.ledger.charge('case_runs', 1, purpose='terminal_selection', execution_key=key)
 152                 extra = dict(research_request=dict(kind='trace', trace_policy=e.config.get('trace_policy', {}))) if e.research else {}
 153                 return e.runner.case(source, e.adapter, instance, seed, on_started=launched, **extra)
 154 
 155             if active(e.config):
 156                 def launched_relative():
 157                     self.archive.add('execution_start',dict(key=key,source_hash=candidate['source_hash'],instance_key=item['key']))
 158                     e.ledger.charge('case_runs',1,purpose='terminal_selection',execution_key=key)
 159                 record,reused=self.measurements.execute_case(e,source,instance,seed,
 160                     active_parallel_cases=contract.get('active_parallel_cases',e.workers),on_started=launched_relative)
 161                 key=record['observation_id']
 162             else:record, reused = self.measurements.obtain(key, identity, execute)
 163             if not any(r['key'] == key for r in self.archive.of('execution')):
 164                 self.archive.add('execution', dict(key=key, source_hash=candidate['source_hash'],
 165                                                   reused=reused, record=record))
 166             objective = record.get('objective')
 167             valid = bool(record.get('valid')) and isinstance(objective, (int, float)) and math.isfinite(objective) and objective > 0
 168             return dict(instance_key=item['key'], valid=valid,
 169                         **{('training_score' if active(e.config) else 'gap_pct'):100 * (objective / item['reference'] - 1) if valid else None},
 170                         error=record.get('error'), observation_key=key)
 171 
 172         results = {}
 173         for item, record in completed_tasks(jobs(), work, e.workers):
 174             results[item['key']] = record
 175             if e.config.get('console_progress') and (len(results) % 8 == 0 or len(results) == len(rows)):
 176                 print(f'Select {candidate["candidate_id"]} | {len(results)}/{len(rows)} | workers={e.workers}', flush=True)
 177         return [results[r['key']] for r in rows]
```

原行号 179–233：

```python
 179     def select(self, *, allow_execute=True):
 180         snapshot = self.snapshot()
 181         identity = digest(canonical(snapshot))
 182         directory = self.archive.root / identity
 183         if not allow_execute and not (directory / 'summary.json').is_file():
 184             raise ValueError('completed terminal selection required to verify export')
 185         directory.mkdir(exist_ok=True)
 186         manifest = directory / 'manifest.json'
 187         if manifest.exists():
 188             if load_json(manifest) != snapshot:
 189                 raise ValueError('terminal selection manifest changed')
 190         else:
 191             _atomic(manifest, canonical(snapshot))
 192         scores = []
 193         relative=active(self.engine.config)
 194         score_field='training_score' if relative else 'gap_pct'
 195         original_count = len(snapshot['original'])
 196         rows = snapshot['original'] + snapshot['sample']
 197         for candidate in snapshot['candidates']:
 198             records = self._execute(candidate, rows, snapshot, allow_execute)
 199             valid = all(r['valid'] for r in records)
 200             original = statistics.fmean(r[score_field] for r in records[:original_count]) if valid else None
 201             challenge = statistics.fmean(r[score_field] for r in records[original_count:]) if valid else None
 202             scores.append(dict(candidate_id=candidate['candidate_id'], source_hash=candidate['source_hash'],
 203                                valid=valid, original_gap_pct=original, challenge_sample_gap_pct=challenge,
 204                                score=(original + challenge) / 2 if valid else None,
 205                                sample_ids=[r['key'] for r in snapshot['sample']], cases=records))
 206         if relative:
 207             for value in scores:
 208                 value['original_training_score']=value.pop('original_gap_pct')
 209                 value['challenge_sample_training_score']=value.pop('challenge_sample_gap_pct')
 210         eligible = [r for r in scores if r['valid']]
 211         if not eligible:
 212             _atomic(directory / 'failed_scores.json', canonical(scores))
 213             raise RuntimeError('no valid candidate on the common selection sample; no baseline substituted')
 214         # Stable input order breaks exact ties in favor of the earliest source.
 215         best = min(eligible, key=lambda r: r['score'])
 216         candidate = next(c for c in snapshot['candidates'] if c['source_hash'] == best['source_hash'])
 217         winner = dict(candidate, fitness=best['score'], eligibility=True,
 218                       fitness_scope='terminal common sample; not current-round fitness',
 219                       selection_score=best['score'], selection_metric=snapshot['metric'])
 220         if relative:winner.update(original_training_score=best['original_training_score'],challenge_sample_training_score=best['challenge_sample_training_score'])
 221         else:winner.update(original_gap_pct=best['original_gap_pct'],challenge_sample_gap_pct=best['challenge_sample_gap_pct'])
 222         result = dict(identity=identity, rounds=snapshot['rounds'], winner=winner, scores=scores,
 223                       metric=snapshot['metric'], pool_count=len(snapshot['pool_keys']), sample_count=len(snapshot['sample']),
 224                       original_count=original_count, manifest=str(manifest.resolve()),
 225                       summary=str((directory / 'summary.json').resolve()),
 226                       scope='training archive sample estimate; not TSPLIB or a full-population optimum certificate')
 227         result_path = directory / 'summary.json'
 228         if result_path.exists() and load_json(result_path) != result:
 229             raise ValueError('terminal selection result changed')
 230         if not result_path.exists():
 231             _atomic(result_path, canonical(result))
 232             self.archive.add('selection_complete', dict(identity=identity, summary=str(result_path.resolve())))
 233         return result
```

## E12 · `0921/cef/tasks.py`

SHA-256: `9a0e4a666f25e5775626fd09bf1182f853c1cb351921e7763c5b522ebec67f50`

原行号 8–34：

```python
   8     def __init__(self,task,training_protocol=None):
   9         if task not in ('tsp','fssp'): raise ValueError('unknown task')
  10         self.task=task
  11         self.training_protocol=training_protocol
  12     @property
  13     def description(self):
  14         common='Implement the complete solve(instance, time_limit_s, seed) -> {"solution": permutation} module. All internal algorithms, functions and data structures may change; evaluator and resources may not. '
  15         if self.training_protocol=='relative_baseline_dynamic_v1':
  16             return common+'Symmetric Euclidean TSP: original64 and dynamic supplemental64, equal group weights. Minimize mean relative path-length difference percent to the immutable initial complete solver on the same matrices and execution contract. Negative values are retained. This is not an optimality gap. Supplemental challenges cover 100/500/1000 cities.'
  17         if self.training_protocol:
  18             return common+'Symmetric Euclidean TSP. Search uses fixed original64 plus supplemental64. Minimize the arithmetic mean of all 128 per-instance reference-gap percentages; each group has equal weight. Original references are author-supplied Concorde costs; supplemental references are independently numerically bounded unrounded tours with recorded lower bounds. References and group identities are hidden from the solver. Group scores describe the measured tradeoff; original-group performance is not guaranteed to remain unchanged.'
  19         return common+('Symmetric TSP: instance.distance_matrix is a square nonnegative matrix. Minimize tour length; search fitness is mean gap percentage relative to Concorde reference, hidden from solver.' if self.task=='tsp' else 'Permutation flowshop: instance.processing_times[job][machine] is a nonnegative matrix. All jobs visit machines in order. Minimize mean raw makespan.')
  20     @property
  21     def fitness_metric(self):
  22         if self.training_protocol=='relative_baseline_dynamic_v1':
  23             return dict(name='mean_relative_length_to_fixed_baseline_pct',unit='percent',direction='minimize',aggregation='arithmetic_mean; original64 + supplement64, equal group weights',groups=['original','supplement'],reference='one frozen legal execution of initial complete solver; not an optimum')
  24         if self.training_protocol:
  25             return dict(name='mean_reference_gap_pct',unit='percent',direction='minimize',
  26                 aggregation='arithmetic_mean; 64 original + 64 supplement, equal group weights',
  27                 groups=['original','supplement'],reference='mixed author references and independently numerically bounded tours')
  28         return dict(name='mean_gap' if self.task=='tsp' else 'mean_makespan',
  29                     unit='percent' if self.task=='tsp' else 'processing_time', direction='minimize',
  30                     aggregation='arithmetic_mean')
  31     def format_fitness(self,value):
  32         if value is None: return None
  33         return format(value,'.10g')+('%' if self.task=='tsp' else '')
  34     def seed_source(self):
```

## E13 · `0921/cef/reporting.py`

SHA-256: `24caf66dd55fcaa7e66b0962ccae4f0c14ba7858aa834ef9449e60df80b7a9ff`

原行号 12–75：

```python
  12 def verify_export(run_dir):
  13     root=Path(run_dir); a=Archive(root); result=json.loads((root/'result.json').read_text(encoding='utf-8'))
  14     b=result['best']
  15     with (root/'best_solver.py').open(encoding='utf-8',newline='') as f: exported=f.read()
  16     if not b or digest(exported)!=b['source_hash']: raise ValueError('frozen output hash mismatch')
  17     source=a.read_source(b['source_hash'])
  18     from .engine import Engine
  19     config=a.of('manifest')[0]
  20     if config.get('alternating_agents'):
  21         from .alternating import AlternatingEngine
  22         restored=AlternatingEngine(config,None)
  23     else:restored=Engine(config,None)
  24     if restored.selector is not None:restored.selector.panel()
  25     actual=(restored.select_output(allow_execute=False)['winner']
  26             if config.get('terminal_selection') and result['status']=='finished' else restored.best())
  27     if not actual or (actual['candidate_id'],actual['source_hash'],actual['fitness'])!=(b['candidate_id'],b['source_hash'],b['fitness']): raise ValueError('export is not archive-ranked best candidate')
  28     return a,result,source
  29 
  30 def final_test(run_dir,output,rows,repeats,seed_map):
  31     a,result,source=verify_export(run_dir); c=a.of('manifest')[0]
  32     if result['status'] not in ('finished','budget_terminated'): raise ValueError('freeze a successfully terminated search before final testing')
  33     if repeats!=c['test_repeats'] or type(repeats) is not int or repeats<=0: raise ValueError('test repeats mismatch')
  34     if canonical(rows)!=canonical(c['data_manifest']['test']): raise ValueError('test manifest differs from frozen search configuration')
  35     if any(f'{r["id"]}:{i}' not in seed_map for r in rows for i in range(repeats)): raise ValueError('complete test seed map required before launch')
  36     audit_test(c['task'],rows)
  37     metric={}
  38     if c['task']=='tsp':
  39         identifiers={r.get('evaluation_metric') for r in rows}
  40         if identifiers=={TSPLIB_METRIC}:
  41             metric=dict(evaluation_metric=TSPLIB_METRIC,distance_rule=TSPLIB_DISTANCE_RULE,reference_rule=TSPLIB_REFERENCE_RULE)
  42         elif identifiers=={UNROUNDED_TSPLIB_METRIC}:
  43             metric=dict(evaluation_metric=UNROUNDED_TSPLIB_METRIC,distance_rule=UNROUNDED_DISTANCE_RULE,reference_rule=UNROUNDED_REFERENCE_RULE)
  44         elif any(identifiers):raise ValueError('mixed TSPLIB evaluation metrics')
  45     output=Path(output); output.mkdir(parents=True,exist_ok=False)
  46     limit=c['solver_time_limit_s'] if c.get('diagnostic_run') else 60
  47     workers=c.get('evaluation_workers',1)
  48     adapter=TaskAdapter(c['task']); runner=Runner(limit,c.get('memory_mb',1024))
  49     freeze=dict(search_best=result['best'],source_hash=digest(source),benchmark=rows,test_repeats=repeats,seeds=seed_map,search_journal_hash=digest((a.path).read_text(encoding='utf-8')),diagnostic_run=c.get('diagnostic_run',False),solver_time_limit_s=limit,evaluation_workers=workers)
  50     freeze.update(metric)
  51     (output/'freeze.json').write_text(canonical(freeze),encoding='utf-8')
  52     scores=[]
  53     def jobs():
  54         for repeat in range(repeats):
  55             for row in rows:
  56                 yield repeat,row,adapter.load(row),seed_map[f'{row["id"]}:{repeat}']
  57     def work(item):
  58         repeat,row,instance,seed=item
  59         return runner.case(source,adapter,instance,seed)
  60     total=len(rows)*repeats
  61     for item,r in completed_tasks(jobs(),work,workers):
  62         repeat,row,instance,seed=item
  63         r.update(instance_id=row['id'],repeat=repeat,source_hash=digest(source),reference=row['reference'])
  64         r['gap_pct']=100*(r['objective']/row['reference']-1) if r['valid'] else None
  65         r.update(metric)
  66         if metric:r['original_distance_gap_pct' if metric['evaluation_metric']==TSPLIB_METRIC else 'unrounded_reference_gap_pct']=r['gap_pct']
  67         with (output/'results.jsonl').open('a',encoding='utf-8',newline='\n') as f: f.write(canonical(r)+'\n')
  68         scores.append(r)
  69         if c.get('console_progress') and (len(scores)%8==0 or len(scores)==total):
  70             print(f'Test | {len(scores)}/{total} | workers={workers}',flush=True)
  71     # Completion order is nondeterministic; aggregate in frozen benchmark order.
  72     rank={row['id']:i for i,row in enumerate(rows)}
  73     scores.sort(key=lambda r:(r['repeat'],rank[r['instance_id']]))
  74     summary=dict(valid=all(r['valid'] for r in scores),count=len(scores),mean_gap_pct=statistics.fmean(r['gap_pct'] for r in scores) if all(r['valid'] for r in scores) else None,source_hash=digest(source),search_unchanged=digest(a.path.read_text(encoding='utf-8'))==freeze['search_journal_hash'])
  75     summary.update(diagnostic_run=c.get('diagnostic_run',False),solver_time_limit_s=limit,evaluation_workers=workers)
```

## E14 · `0921/data_research_strategies/facts.jsonl`

SHA-256: `5095e9749a8706e35844c86cef3ded6e96e7a85418521045ab6f2c1f2f2295c2`

原行号 1–3：

```python
   1 {"data": {"kind": "data"}, "kind": "scope", "seq": 0, "time": 1794707154.865248}
   2 {"data": {"reason": "initial existing workflow", "source_hash": "b7cd28296f0c77f08cf70fe25fac1162d83d5e6af0f746f13d4285a6559c3235"}, "kind": "activated", "seq": 1, "time": 1794707154.8702338}
   3 {"data": {"previous_source_hash": "b7cd28296f0c77f08cf70fe25fac1162d83d5e6af0f746f13d4285a6559c3235", "reason": "finish_task consumes the validated flat task submission; not a measured RSI improvement", "source_hash": "594b566d2fa0bd7ba876d84a1179721b87acc0979abe4bd7b9a06a1f28f4bb63"}, "kind": "builtin_contract_repaired", "seq": 2, "time": 1794731709.9245234}
```

## E15 · `0921/research_strategies/facts.jsonl`

SHA-256: `218bdf064495051c6f724470574444d627fc93720b342612b046633c095112e1`

原行号 1–3：

```python
   1 {"data": {"kind": "algorithm"}, "kind": "scope", "seq": 0, "time": 1794707161.759236}
   2 {"data": {"reason": "initial existing workflow", "source_hash": "785295c94b5d44a56a299dc04e2917e860d2f5965728325e981a099b4ac0427c"}, "kind": "activated", "seq": 1, "time": 1794707161.7622359}
   3 {"data": {"previous_source_hash": "785295c94b5d44a56a299dc04e2917e860d2f5965728325e981a099b4ac0427c", "reason": "finish_task consumes the validated flat task submission; not a measured RSI improvement", "source_hash": "46a42c86e6cb8a3651e0c0478ee84e4257d1fe3d65817212cfab4d3bb89c86f0"}, "kind": "builtin_contract_repaired", "seq": 2, "time": 1794735872.7553291}
```
