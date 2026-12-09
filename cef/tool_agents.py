"""Native investigation tasks attached to the existing CEF role boundaries."""
import copy
import hashlib
import json
import uuid
import time
from pathlib import Path

import numpy as np

from .instance_design import generate_coordinates
from .patch import check_source, compose
from .protocol import validate_planner
from .recipes import normalize_rules, dispatch, city_count
from .store import canonical
from .task_tools import TaskTools
from .tool_session import ToolSession



def binding(value):
    return dict(type='text' if isinstance(value,str) else 'json',value=value)


def material_shape(value):
    if isinstance(value,list):return dict(type='array',length=len(value),item_shape=material_shape(value[0]) if value else None)
    if isinstance(value,dict):return dict(type='object',fields={str(k):type(v).__name__ for k,v in value.items()})
    return dict(type=type(value).__name__)


def coordinate_receipt(root,item,n_cities):
    n_cities=city_count(item,n_cities)
    identity=dict(plan=item,n_cities=n_cities)
    key=hashlib.sha256(canonical(identity).encode()).hexdigest()[:24]
    return Path(root)/'generated'/(key+'.json'),identity


def _training_materials(engine):
    from .instance_refs import freeze_instance

    cases=[]
    for row in engine.rows:
        if row.get('split')!='train':raise ValueError('task materials must be training only')
        npz_path = (row.get('path') if engine.config.get('agent_task_runtime_v2')
                    and 'instance' not in row and engine.adapter.task != 'cvrp' else None)
        instance=engine.adapter.load(row, matrix_array=True) if npz_path else engine.adapter.load(row)
        if row.get('path'):
            with np.load(row['path'],allow_pickle=False) as z:
                coordinates=z['coordinates'].tolist() if 'coordinates' in z else None
        else:coordinates=None
        item=dict(id=row['id'],solver_seed=engine.config['evaluation_seed_manifest'].get(row['id']),seed=engine.config['evaluation_seed_manifest'].get(row['id']),
                  training_group=row.get('training_group','original'),reference=row.get('reference',instance.get('reference')))
        if 'panel_role' in row:
            item['panel_role']=row['panel_role']
        if 'training_baseline' in instance or 'training_baseline' in row:
            item['training_baseline']=copy.deepcopy(row.get('training_baseline',instance.get('training_baseline')))
        if engine.config.get('agent_task_runtime_v2'):
            item.update(instance=freeze_instance(engine.adapter.solver_input(instance),
                        engine.archive.root/'matrix_objects', npz_path=npz_path),
                        coordinates=coordinates, board_id=engine.eval_hash)
        elif coordinates is not None:item['coordinates']=coordinates
        else:item['instance']=instance
        if row.get('generator_seed') is not None:item['generator_seed']=row['generator_seed']
        cases.append(item)
    from .research_progress import progress_view
    progress=progress_view(engine.archive)
    records=[{k:v for k,v in row.items() if k not in ('isolation',)}
             for row in engine.archive.of('execution') if row.get('config_hash')==engine.eval_hash]
    # One actual observation may have several reuse views. Keep distinct per-case
    # records by observation ID/source candidate, rather than inflating evidence.
    unique={str(r.get('observation_id',r['execution_id']))+':'+r['candidate_id']:r for r in records}
    materials={'training_cases.json':binding(cases),'training_records.json':binding(list(unique.values())),
            'evaluation_contract.json':binding(dict(
                fitness_metric=engine.adapter.fitness_metric,current_evaluation_hash=engine.eval_hash,
                field_definitions=dict(config_hash='Evaluation conditions and data epoch identity; not program identity.',
                    candidate_id='Program candidate identity; source_hash identifies its code.',
                    observation_id='One recorded execution observation; reused views are not independent samples.',
                    training_group='Original or supplemental instance group.'),
                comparison='Formal selection compares eligible complete programs measured in the same current data epoch.'))}
    for feedback in engine.archive.of('round_feedback')[-2:]:
        artifact=feedback['artifact']
        if hashlib.sha256(Path(artifact['path']).read_bytes()).hexdigest()!=artifact['sha256']:
            raise RuntimeError('round feedback evidence changed')
        report=json.loads(Path(artifact['path']).read_text(encoding='utf-8'))
        materials[feedback['artifact_id']]=binding(report)
        if engine.config.get('solver_submission_v1'):
            for comparison in report.get('comparisons', []):
                for key in ('parent_source_id','child_source_id'):
                    source_id=comparison.get(key)
                    if source_id and source_id not in materials:
                        materials[source_id]=binding(engine.archive.read_source(source_id.split(':',1)[1]))
    if engine.config.get('agent_task_runtime_v2'):
        for evidence in engine.archive.of('agent_tool_evidence'):
            path=Path(evidence['path'])
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=evidence['sha256']:
                raise RuntimeError('immutable tool evidence changed: '+evidence['evidence_id'])
            value=json.loads(raw)
            material=binding(value)
            if path.name.endswith('.experiment.json') and isinstance(value,dict) and value.get('result_storage')=='jsonl_v1':
                material['probe_file']=dict(path=str(path),sha256=evidence['sha256'])
            materials[evidence['evidence_id']]=material
    from .research_progress import data_observations
    materials['data_observations.json']=binding(data_observations(cases,list(unique.values())))
    materials['research_progress.json']=binding(progress)
    return materials


def _run(engine,model,role,payload,root,artifacts,submit,summary,settings=None,data_context=None):
    settings=settings or engine.config
    v2=bool(engine.config.get('agent_task_runtime_v2'))
    efficient=bool(engine.config.get('exploration_efficiency_v1'))
    program=None;prepared={}
    algorithm_program=(engine.config.get('research_policy_registry') or engine.config.get('research_policy_source')) and role in ('planner','editor','research_improver')
    data_program=(engine.config.get('data_policy_registry') or engine.config.get('data_policy_source')) and role in ('data_designer','data_research_improver')
    if algorithm_program or data_program:
        if not v2:raise ValueError('executable research programs require runtime v2')
        from .research_policy import prepare_program_task
        original = artifacts
        program,prepared,artifacts=prepare_program_task(engine,root,role,payload,original)
        # Only host-provided bindings may carry a reference to a file.
        artifacts = {key: original[key] if key in original else
                     {'type': value['type'], 'value': value['value']} for key, value in artifacts.items()}
        summary=dict(summary,research_program=dict(source_hash=program.source_hash,context=prepared.get('context',{})))
    frozen=copy.deepcopy(artifacts)
    task_payload=copy.deepcopy(payload)
    if v2 and role=='editor':
        task_payload.pop('parent_code',None)
        task_payload['parent_source_artifact']='parent.py'
    if role!='editor':
        for key in ('calibration_solver','current_program'):task_payload.pop(key,None)
        if 'current_rules' in task_payload:
            task_payload['current_rules']=[dict({k:v for k,v in rule.items() if k!='source'},source_artifact=f'generator_{i}.py')
                                          for i,rule in enumerate(task_payload['current_rules'])]
    frozen['task.json']=binding(task_payload)
    if efficient:
        from .task_worker import capability_manifest
        frozen['analysis_contract.json']=binding(capability_manifest())
    if v2:
        from .task_tools import _atomic
        bound=Path(root)/'bound_materials.json'
        if bound.exists():
            saved=json.loads(bound.read_text(encoding='utf-8'))
            if saved['task.json']!=frozen['task.json']:raise RuntimeError('original task payload changed')
            frozen=saved
        else:_atomic(bound,canonical(frozen))
    index=[dict(id=k,type=v['type'],characters=len(v['value'] if isinstance(v['value'],str) else canonical(v['value'])),
                sha256=hashlib.sha256((v['value'] if v['type']=='text' else canonical(v['value'])).encode()).hexdigest())
           for k,v in sorted(frozen.items())]
    if efficient:
        for item in index:item['value_shape']=material_shape(frozen[item['id']]['value'])
    task=TaskTools(root,frozen,lambda path:submit(path,task) if efficient and data_context is not None else submit(path),
        timeout_s=settings.get('tool_timeout_s',10),runtime_v2=v2)
    if role == 'data_designer' and engine.config.get('solver_submission_v1'):
        from .integrated_data import data_candidate_example
        from .relative_baseline import TARGET_SIZES, active

        keep_available = (engine.config.get('exploration_efficiency_v1')
                          and payload.get('retained_data_covers_target_scope', True))
        task.data_candidate_example = lambda *, keep=False: data_candidate_example(
            keep=keep and keep_available, required_city_counts=TARGET_SIZES if active(engine.config) else ())
    if v2:
        from .task_experiments import TaskExperiments
        experiments=TaskExperiments(engine,task,data_context=data_context)
        task.experiment=experiments.run
        task.enable_research(experiments)
        if engine.config['task']=='cvrp':
            for schema in task.schemas:
                properties=schema['function'].get('parameters',{}).get('properties',{})
                if 'trace' in properties:properties['trace']={'type':'boolean','enum':[False],'description':'CVRP experiments execute complete routes without the TSP path-trace interface.'}
                properties.pop('initial_solutions',None)
        if data_context is not None:
            task.enable_data_measurement(experiments.measure_data_candidate)
            if engine.config['task']=='cvrp':
                next(s['function'] for s in task.schemas if s['function']['name']=='measure_data_candidate')['description']=(
                    'Measure selected indices of the fixed 64-case CVRP plan using the final generator, seeds, '
                    'current complete solver and original-matrix scoring. References are independently route-validated '
                    'PyVRP feasible upper bounds, not certified optima. Returns percent reference gaps and per-case '
                    'results, errors and evidence. Subset means are not full-plan means. No data selection or task completion.')
        if efficient:
            task.enable_efficiency(role)
            task.experiment_batch=experiments.run_batch
    if program:
        from .research_policy import PLAN_SCHEMA
        task.schemas.append(copy.deepcopy(PLAN_SCHEMA))
    if engine.config.get('data_discrimination_v1') and data_context is not None:
        tool=next(t['function'] for t in task.schemas if t['function']['name']=='measure_data_candidate')
        tool['description']=('Compare two measured complete solvers on identical generated fixed-plan instances. '
            'No optimal reference is computed. Returns raw lengths, both winning directions, errors and evidence. '
            'Optional solver_seeds explicitly repeats the comparison. Subsets do not establish full-plan quality.')
        tool['parameters']['properties']['solver_seeds']={'type':'array','items':{'type':'integer'},'minItems':1,'uniqueItems':True}
    workflow=bool(engine.config.get('research_workflow_tools_v1'))
    if workflow:
        from .workflow_tools import enable_workflow_tools,tool_observation
        enable_workflow_tools(engine,task,role)
        if data_context is not None:
            measured=next(s['function'] for s in task.schemas if s['function']['name']=='measure_data_candidate')
            measured['parameters']['properties']['rules']={'type':'array','minItems':1,'items':{
                'type':'object','properties':{'name':{'type':'string'},'source_artifact':{'type':'string'},
                'parameters':{'type':'object'},'weight':{'type':'number','exclusiveMinimum':0},
                'n_cities':{'type':'integer','minimum':3}},
                'required':['name','source_artifact','parameters','weight'],'additionalProperties':False}}
            measured['parameters']['required']=['case_indices']
            measured['description']+=' Supply exactly one of candidate_path or rules. rules may reference saved generator.py directly using source_artifact; the host resolves source, saves a self-contained candidate_path and measures the same fixed formal plan. No manual JSON assembly or surrogate solve is needed.'
    maximum=settings.get('tool_max_turns') if v2 else settings.get('tool_max_turns',32)
    initial=dict(role=role,task=summary,artifacts=index,max_model_turns=maximum)
    if data_context is not None:
        initial['measured_starting_point']=dict(current_reports=payload.get('previous_results',[]),coordinate_source='training_cases.json',joined_measurements='data_observations.json',generator_sources=[k for k in frozen if k.startswith('generator_')])
    from .task_prompts import research_system
    if role in ('research_improver','data_research_improver'):
        system=('Improve the executable research program in research_program.py using the supplied training '
                'trajectories and measured program comparisons. Edit actual Python behavior, then submit '
                'a JSON object with source_path (workspace Python file), reason, and evidence_ids. '
                'The program implements prepare_task(role,payload,materials,history), '
                'plan_experiments(request,history), finish_task(role,submission,history). '
                'The same program organizes algorithm-design and research-program improvement tasks. '
                'Your proposal will be evaluated by the complete solvers it produces and actual resources. '
                'Use existing tools for checks; submission is a proposal, not proof of improvement.')
        if role=='data_research_improver':system+=' This data program additionally implements rank_data(report,history), returning a finite numeric ranking list or None, and select_sources(current_source,candidates,history), returning [current_source,measured_historical_source] or [] to retain data. Its research controls Data Designer; algorithm research and fixed selection conditions stay identical during comparison.'
    else:
        system=research_system('whole_solver' if role=='planner' and engine.config.get('solver_submission_v1') else role)
    if engine.config['task']=='cvrp':
        if role=='data_designer':
            from .cvrp_agents import DATA_SYSTEM
            system=DATA_SYSTEM
        else:system+='\n'+engine.adapter.description
    if engine.config.get('data_discrimination_v1') and role=='data_designer':
        system=('Deliver one reproducible supplemental-data proposal for the complete solvers in task.json. '
            'Use observed differences between these solvers to choose scale, structure and parameters. '
            'measure_data_candidate compares true path lengths without optimal references; inspect both winning '
            'directions and errors. Geometry alone does not establish a performance difference. Submit rules '
            'or action=keep_current with reason and evidence_ids. Rules have name, source/source_artifact, '
            'parameters, positive weight and optional n_cities>=3. generate(n_cities,seed,parameters) returns '
            'reproducible distinct coordinates in [0,1]. Final preparation still checks the full fixed plan and reliable references. '
            'Read research_program.py for the executable data strategy and existing findings before repeating work.')
    if role=='data_designer' and engine.config.get('tsp_v12'):
        system+=(
            '\nUpdate ONLY dynamic32; anchor32 never changes. Each candidate rule must specify n_cities '
            'of 100, 500 or 1000; supply rules for all three sizes. The host fixes case slots to 14/7/11. '
            'Each size must contain at least two measured geometry families with two cases from each '
            'family. Mix separated balanced clusters with, for example, strips, rings or diffuse clouds. '
            'Inspect paired lengths under the modes described in task.json. In self_horizon, the two '
            'sides use the same solver and seed with full and 20% time windows. It needs a clear full-window '
            'win. Distinct solvers need wins in both directions. Compare equal-size-weight absolute log '
            'ratios against the retained dynamic cases. After 25 requests the host retains current data.'
        )
    if program and prepared.get('instructions'):system+='\n'+prepared['instructions']
    if v2:
        initial['capabilities']=dict(lightweight_script_seconds=task.timeout_s,
            solver_experiment_seconds=engine.runner.limit,model_sampling=model.config.get('model_sampling'),
            termination='Validated deliverable or explicit external blocker')
    if engine.config.get('console_progress'):
        print(f'{role.title()} task | runtime={"v2" if v2 else "v1"}',flush=True)
    def execute_tool(name,args):
        if program and name=='run_research_plan':
            from .research_policy import program_history
            prior_seconds=program.elapsed_seconds
            try:
                result=program.execute_plan(args['request'],program_history(engine),execute_tool)
            except (ValueError,KeyError,TypeError) as error:
                return dict(ok=False,error=type(error).__name__+': '+str(error))
            finally:
                engine.ledger.charge('analysis_seconds',program.elapsed_seconds-prior_seconds,
                    tool='research_program_plan',task=str(root),program_hash=program.source_hash)
            engine.archive.add('research_program_plan',dict(task=str(root),source_hash=program.source_hash,result=result))
            return result
        tracked=v2 and name in ('run_python','run_solver_experiment','measure_data_candidate','run_experiment_batch','compare_sources','measure_research_focus','continue_comparison','update_research','reproduce_training_case')
        execution_id=uuid.uuid4().hex if tracked else None
        if tracked:engine.archive.add('agent_tool_execution_start',dict(execution_id=execution_id,task=str(root),tool=name))
        result=task.dispatch(name,args)
        if tracked:
            if name=='run_python' and 'wallclock_s' in result:
                engine.ledger.charge('analysis_seconds',result['wallclock_s'],task=str(root),tool=name,execution_id=execution_id)
            engine.archive.add('agent_tool_execution_complete',dict(execution_id=execution_id,task=str(root),tool=name))
        if tracked:
            evidence_id=result.get('execution_artifact_id') or result.get('artifact_id')
            if evidence_id:
                path=task.results/evidence_id.split(':',1)[1]
                entry=dict(evidence_id=evidence_id,path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    task=str(root),tool=name,scope='Actual tool execution; no independent causal-component claim')
                prior=[r for r in engine.archive.of('agent_tool_evidence') if r['evidence_id']==evidence_id]
                if prior and prior[0]!=entry:raise RuntimeError('tool evidence identity changed')
                if not prior:engine.archive.add('agent_tool_evidence',entry)
                result=dict(result,evidence_id=evidence_id)
        proposal=result.pop('_goal_proposal',None)
        if efficient and data_context is not None and proposal is not None:
            completed=task._submit(content=canonical(proposal))
            if completed.get('accepted'):result['task_completion']=completed
            else:
                result['submission_error']=completed.get('error')
                if completed.get('minimal_valid_json'):
                    result['minimal_valid_json']=completed['minimal_valid_json']
        return result
    session_options = {}
    if engine.config.get('solver_submission_v1') and role in ('planner', 'data_designer'):
        from .tool_session import RoundRequestBudget
        group = 'data' if role == 'data_designer' else 'algorithm'
        round_number = (payload.get('global_round') or payload.get('alternating', {}).get('round')
                        or len(engine.archive.of('round_complete')) + 1)
        session_options['round_budget'] = RoundRequestBudget(
            engine.archive, round_number, group, engine.config.get(group + '_max_turns', 96))
        if role == 'data_designer':
            session_options['data_candidate_example'] = task.data_candidate_example
    session=ToolSession(root,model,task.schemas,execute_tool,role=role,system=system,payload=initial,
                        max_turns=maximum,
                        finalize_turns=0 if v2 else 2,runtime_v2=v2,
                        pause_check=(lambda:(engine.archive.root/'pause.request').exists()) if v2 else None,
                        context_window_tokens=engine.config.get('tool_context_window_tokens') if engine.config.get('measured_research_loop_v1') else None,
                        context_storage=task.store_context_result if engine.config.get('measured_research_loop_v1') else None,
                        completion_tools=(['submit_solver_candidate'] if workflow and role=='planner' else
                            ['measure_data_candidate','run_experiment_batch'] if efficient and data_context is not None else None),
                        checkpoint_tools=['checkpoint_context'] if efficient else None,
                        observation_formatter=(lambda name,result:tool_observation(task,name,result)) if workflow else None,
                        **session_options)
    restored=task.restore_completed_writes(session.archive.records)
    if restored:session.archive.add('workspace_restored',dict(files=restored))
    result=session.run()
    if program and not any(r['task']==str(root) for r in engine.archive.of('research_program_task_complete')):
        from .research_policy import program_history
        prior_seconds=program.elapsed_seconds
        try:handoff=program.finish(role,result,program_history(engine))
        finally:
            engine.ledger.charge('analysis_seconds',program.elapsed_seconds-prior_seconds,
                tool='research_program_finish',task=str(root),program_hash=program.source_hash)
        engine.archive.add('research_program_task_complete',dict(task=str(root),role=role,
            source_hash=program.source_hash,handoff=handoff))
    stats=dict(task=str(root),role=role,model_turns=len(session.archive.of('model_completed')),
               tool_calls=len(session.archive.of('tool_completed')),
               python_checks=sum(isinstance(r['call'].get('function'),dict) and r['call']['function'].get('name')=='run_python'
                                 for r in session.archive.of('tool_completed')))
    if not any(r.get('task')==stats['task'] for r in engine.archive.of('agent_task_complete')):
        engine.archive.add('agent_task_complete',stats)
    return result


def run_research_improver(engine,model,store,root,feedback,parent_hash=None):
    """Same research runtime edits itself; acceptance happens only after paired runs."""
    from .research_policy import ResearchProgram
    from .rsi import public_feedback
    parent=parent_hash or store.current()
    artifacts=_training_materials(engine)
    artifacts['program_comparisons.json']=binding(feedback)
    artifacts['current_program.py']=binding(store.archive.read_source(parent))
    edits=store.archive.of('proposed')
    for item in edits:
        key='program_versions/'+item['source_hash']+'.py'
        artifacts[key]=binding(store.archive.read_source(item['source_hash']))
    artifacts['program_edit_history.json']=binding(public_feedback([
        dict(item,source_artifact='program_versions/'+item['source_hash']+'.py') for item in edits]+store.archive.of('comparison')))
    def submit(path):
        value=json.loads(path.read_text(encoding='utf-8'))
        if not value.get('reason') or not isinstance(value.get('evidence_ids'),list):
            raise ValueError('program proposal requires reason and evidence_ids')
        if not isinstance(value.get('source_path'),str):raise ValueError('source_path must name a workspace Python file')
        workspace=(Path(root)/'workspace').resolve()
        source_path=(workspace/value['source_path']).resolve()
        if not source_path.is_relative_to(workspace):raise ValueError('source_path outside task workspace')
        try:source=source_path.read_text(encoding='utf-8')
        except OSError as error:raise ValueError('cannot read proposed research source: '+str(error)) from error
        validation_start=time.monotonic()
        try:program=ResearchProgram(source,kind=store.kind)
        finally:
            engine.ledger.charge('analysis_seconds',time.monotonic()-validation_start,
                task=str(root),tool='validate_research_program')
        if program.source_hash==parent:raise ValueError('proposal has no executable source change')
        allowed=set(artifacts)|engine.known_evidence_ids()
        if not set(value['evidence_ids'])<=allowed:raise ValueError('unknown research evidence')
        return dict(accepted=True,value=dict(source=source,source_hash=program.source_hash,
            parent_hash=parent,reason=value['reason'],evidence_ids=value['evidence_ids']))
    role='data_research_improver' if store.kind=='data' else 'research_improver'
    return _run(engine,model,role,dict(objective='Improve algorithm research quality and efficiency'),
        Path(root),artifacts,submit,dict(goal='Deliver an executable research-program revision'))



def _registered_source(engine, identifier):
    if (not isinstance(identifier,str) or not identifier.startswith('source:') or
            len(identifier)!=71 or any(c not in '0123456789abcdef' for c in identifier[7:])):
        raise ValueError('candidate_source_id must name a registered source:<sha256>')
    try:
        return engine.archive.read_source(identifier[7:])
    except FileNotFoundError as error:
        raise ValueError('candidate_source_id is not registered; use the source_id returned by the saved Python file') from error


class SubmissionValidationError(ValueError):
    def __init__(self, field, value, rule, **context):
        self.validation_errors = [dict(field=field, value=value, rule=rule, **context)]
        super().__init__(field + ': ' + rule + '; received ' + repr(value))


def _validate_evidence(engine, evidence, field, *, include_catalog=True):
    known = engine.known_evidence_ids()
    if not isinstance(evidence, list):
        raise SubmissionValidationError(field, evidence, 'must be an array of actual evidence IDs')
    for index, identifier in enumerate(evidence):
        if not isinstance(identifier, str) or identifier not in known:
            context = {}
            if include_catalog:
                context.update(available_evidence_ids=sorted(known),
                    actual_tool_receipts=[{key:r[key] for key in ('evidence_id','tool','path','sha256') if key in r}
                        for r in engine.archive.of('agent_tool_evidence')])
            raise SubmissionValidationError(f'{field}[{index}]', identifier,
                'must reference existing evidence; choose a real ID supporting the claim, do not invent or auto-replace it',
                **context)


def _validate_planner_submission(engine, value):
    _validate_evidence(engine, value.get('evidence_ids', []), 'evidence_ids')
    validate_planner(value, engine.config, engine.action_context())
    for update in value.get('previous_event_update', []):
        if update.get('card_id') not in {r['card_id'] for r in engine.experiences.cards()}:
            raise ValueError('unknown experience card')
        _validate_evidence(engine, update.get('evidence_ids', []), 'previous_event_update.evidence_ids')


def validate_algorithm_submission(engine,role,payload,value):
    """Same host validation for live submissions and explicit offline recovery."""
    if not isinstance(value,dict):raise ValueError('submission must be a JSON object')
    if role=='planner':
        if engine.config.get('solver_submission_v1'):
            if value.get('action') == 'revise':
                raise ValueError('Use submit_solver_candidate to deliver the full solver and verified evidence.')
            _validate_planner_submission(engine, value)
            return dict(accepted=True, value=value)
        if engine.config.get('research_workflow_tools_v1') and any(k.startswith('prepared_package_') for k in value):
            raise ValueError('prepared_package must be a complete package object; submit_solver_candidate accepts the implemented source_id and actual package edits')
        if (engine.config.get('research_workflow_tools_v1') and value.get('action') == 'revise'
                and value.get('candidate_source_id') and isinstance(value.get('prepared_package'), dict)):
            from .workflow_tools import solver_decision
            decision = solver_decision(engine, value.get('parent_or_target_id'), value['candidate_source_id'],
                                       value['prepared_package'], draft=value)
            return dict(accepted=True, value=decision)
        if value.get('prepared_package') is not None:
            parent=engine.candidates().get(value.get('parent_or_target_id'))
            package=value['prepared_package']
            if not isinstance(package,dict):raise ValueError('prepared_package must be a complete package object')
            if not parent or package.get('parent_id')!=value['parent_or_target_id'] or package.get('parent_hash')!=parent['source_hash']:raise ValueError('prepared package parent mismatch')
            if engine.config.get('research_workflow_tools_v1'):
                validate_algorithm_submission(engine,'editor',dict(parent_id=parent['candidate_id'],
                    parent_hash=parent['source_hash'],parent_code=engine.archive.read_source(parent['source_hash']),
                    edit_count=value.get('edit_count')),package)
                if value.get('candidate_source_id') and compose(engine.archive.read_source(parent['source_hash']),package)['PAB']!=_registered_source(engine,value['candidate_source_id']):
                    raise ValueError('prepared package edits do not reproduce candidate_source_id')
            if len(package.get('edits',[]))!=value.get('edit_count'):raise ValueError('prepared package edit count mismatch')
            if not package.get('issue') or not isinstance(package.get('evidence_ids'),list) or not set(package['evidence_ids'])<=engine.known_evidence_ids():raise ValueError('prepared package evidence invalid')
            check_source(compose(engine.archive.read_source(parent['source_hash']),package)['PAB'],require_research=bool(engine.research))
        if value.get('candidate_source_id'):
            check_source(_registered_source(engine,value['candidate_source_id']),require_research=bool(engine.research))
        _validate_planner_submission(engine, value)
    else:
        if not isinstance(value.get('package_id'),str) or not value['package_id'].strip():
            raise SubmissionValidationError('package.package_id', value.get('package_id'), 'must be a nonempty string')
        if value.get('parent_id')!=payload['parent_id'] or value.get('parent_hash')!=payload['parent_hash']:
            raise SubmissionValidationError('package.parent_id/parent_hash', [value.get('parent_id'),value.get('parent_hash')], 'must match the fixed parent')
        edits=value.get('edits')
        if not isinstance(edits,list) or len(edits)!=payload['edit_count'] or not all(isinstance(e,dict) for e in edits):
            raise SubmissionValidationError('package.edits', edits, 'must contain the fixed number of edit objects')
        if [e.get('edit_id') for e in edits]!=['A','B']:
            raise SubmissionValidationError('package.edits.edit_id', [e.get('edit_id') for e in edits], 'complete PAB requires edits A and B in order')
        spans=[]
        for index, edit in enumerate(edits):
            replacements=edit.get('exact_replacements')
            if not isinstance(replacements,list) or not replacements or not all(isinstance(r,dict) and
                isinstance(r.get('old'),str) and isinstance(r.get('new'),str) for r in replacements):
                raise SubmissionValidationError('package.edits['+str(index)+'].exact_replacements', replacements, 'requires nonempty string old/new replacement objects')
            for ri, replacement in enumerate(replacements):
                old=replacement['old']
                field='package.edits['+str(index)+'].exact_replacements['+str(ri)+'].old'
                if not old or payload['parent_code'].count(old)!=1:
                    raise SubmissionValidationError(field, old, 'anchor must occur exactly once in the fixed parent source',
                        occurrences=payload['parent_code'].count(old))
                start=payload['parent_code'].index(old);end=start+len(old)
                if any(start<b and a<end for a,b in spans):
                    raise SubmissionValidationError(field, old, 'replacement overlaps another edit anchor')
                spans.append((start,end))
        if not isinstance(value.get('issue'),str) or not value['issue'].strip():
            raise SubmissionValidationError('package.issue',value.get('issue'),'must state the research issue')
        _validate_evidence(engine, value['evidence_ids'], 'package.evidence_ids')
        if not isinstance(value.get('joint_reason'), str) or not value['joint_reason'].strip():
            raise SubmissionValidationError('package.joint_reason', value.get('joint_reason'), 'must explain why the actual A+B edits belong together')
        for index, edit in enumerate(edits):
            for field in ('purpose', 'prediction'):
                if not isinstance(edit.get(field), str) or not edit[field].strip():
                    raise SubmissionValidationError('package.edits['+str(index)+'].'+field, edit.get(field), 'must be a nonempty Agent-authored research statement')
        variants=compose(payload['parent_code'],value)
        check_source(variants['PAB'],require_research=bool(engine.research))
    return dict(accepted=True,value=value)


def run_algorithm_task(engine,model,role,payload,call_id):
    if role not in ('planner','editor') or (role != 'planner' and engine.config.get('solver_submission_v1')):
        raise ValueError('unknown algorithm task role')
    artifacts=_training_materials(engine)
    source=payload.get('parent_code',payload.get('current_program'))
    if source is not None:artifacts['parent.py']=binding(source)
    handoff=payload.get('decision',{}).get('candidate_source_id')
    if handoff:
        if not isinstance(handoff,str) or not handoff.startswith('source:'):raise ValueError('candidate_source_id must be immutable source ID')
        artifacts['proposed_candidate.py']=binding(engine.archive.read_source(handoff.split(':',1)[1]))
    # Material content is accessible through tools, not repeated in every prompt.
    summary={k:payload[k] for k in ('alternating','active_parent','global_best','parent_id','parent_hash',
        'edit_count','decision','training_group_scores','action_context','fitness_metric','previous_round_feedback') if k in payload}
    if handoff:summary['candidate_handoff']=dict(source_artifact='proposed_candidate.py',source_id=handoff,remaining_questions=payload.get('decision',{}).get('open_questions',[]))
    summary['goal']='Test one hypothesis and submit a complete solver' if engine.config.get('solver_submission_v1') else (
        'Select next algorithm-design action' if role=='planner' else 'Implement the requested solver revision')
    if engine.config.get('algorithm_focus'):
        summary['research_focus']=engine.config['algorithm_focus']
    root=engine.archive.root/'agent_tasks'/call_id.replace(':','_')
    def submit(path):
        value=json.loads(path.read_text(encoding='utf-8'))
        return validate_algorithm_submission(engine,role,payload,value)
    return _run(engine,model,role,payload,root,artifacts,submit,summary)


def run_data_task(engine,model,payload,root,settings):
    from .integrated_data import save_json
    root=Path(root)
    artifacts=_training_materials(engine)
    artifacts['parent.py']=binding(payload['calibration_solver'])
    for i,rule in enumerate(payload.get('current_rules',[])):
        artifacts[f'generator_{i}.py']=binding(rule['source'])
    summary={k:payload[k] for k in ('n_cities','instances','instance_seeds','global_round',
        'global_total_rounds','previous_results','recent_data_selections','objective','solver_seconds','solver_seed','previous_round_feedback') if k in payload}
    for key in ('comparison_sources','comparison_programs','previous_pair_report','retained_data_covers_target_scope',
                'witness_mode','dynamic_quotas','frozen_anchor_case_ids'):
        if key in payload:summary[key]=payload[key]
    summary['current_rules']=[{k:v for k,v in r.items() if k!='source'} for r in payload.get('current_rules',[])]
    summary['city_count_policy']=dict(default_n_cities=payload['n_cities'],
        rule_override='n_cities',minimum=3,mixed_sizes=True)
    summary['fitness_metric']=engine.adapter.fitness_metric
    if settings.get('tsp_v12'):
        summary['city_count_policy'].update(fixed_dynamic_quotas=payload['dynamic_quotas'],
                                           rule_override='n_cities (required; selects rule applicability)')
    from .relative_baseline import active, TARGET_SIZES, validate_coverage
    if active(engine.config):
        summary['training_city_counts']=list(TARGET_SIZES)
        summary['city_count_policy']['required_dispatched_sizes']=list(TARGET_SIZES)
    summary['goal']=payload.get('task','Deliver a complete reproducible supplemental-generator proposal; investigate actual measured weaknesses as useful.')
    def submit(path,tools=None):
        value=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(value,dict):raise ValueError('proposal must be a JSON object')
        if engine.config.get('exploration_efficiency_v1'):
            from .integrated_data import is_keep_current, validate_keep_current
            if is_keep_current(value):
                if active(engine.config) and not payload.get('retained_data_covers_target_scope',True):
                    raise ValueError('retained bootstrap data do not cover the declared training sizes; submit a covering generator proposal')
                return dict(accepted=True,value=validate_keep_current(value,engine))
            value=tools.resolve_data_proposal(value)
        rules=normalize_rules(value)
        if settings.get('tsp_v12'):
            from .v12_panel import dynamic_plan, topology, validate_dynamic_topology
            plan=dynamic_plan(rules,payload['instance_seeds'])
        else:
            plan=dispatch(rules,payload['instance_seeds'])
        if active(engine.config):validate_coverage(plan,settings['n_cities'])
        versions={r['version']:r for r in rules}
        prepared_root=None
        if engine.config.get('measured_research_loop_v1'):
            from .integrated_data import candidate_preparation
            _,_,prepared_root=candidate_preparation(root,value,payload['instance_seeds'],settings)
        def check_measured_points(item,points):
            prepared=prepared_root/'cases'/item['id']/'prepared.json' if prepared_root else None
            if prepared is not None and prepared.is_file():
                row=json.loads(prepared.read_text(encoding='utf-8'))['row']
                if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()!=row['sha256']:
                    raise ValueError('previously measured instance changed')
                with np.load(row['path'],allow_pickle=False) as z:
                    if not np.array_equal(z['coordinates'],np.asarray(points)):
                        raise ValueError('generator differs from previously measured coordinates for '+item['id'])
        matrices=[engine.adapter.load(row)['distance_matrix'] for row in engine.frozen_config['data_manifest']['train']
                  if row.get('training_group')!='supplement'] if engine.config.get('exploration_efficiency_v1') else []
        dynamic_geometry=[]
        def check_geometry(item, points):
            xy=np.asarray(points)
            matrix=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
            matrices.append(matrix)
            if settings.get('tsp_v12'):
                dynamic_geometry.append(dict(n_cities=item['n_cities'],geometry=topology(xy,matrix)))
        for index,item in enumerate(plan):
            n=city_count(item,settings['n_cities'])
            rule=versions[item['rule_version']]
            generated,identity=coordinate_receipt(root,item,n)
            generated.parent.mkdir(parents=True,exist_ok=True)
            if generated.exists():
                old=json.loads(generated.read_text(encoding='utf-8'))
                if old['identity']==identity:
                    check_measured_points(item,old['coordinates'])
                    check_geometry(item,old['coordinates'])
                    continue
            started=time.monotonic();validation_id=uuid.uuid4().hex
            v2=engine.config.get('agent_task_runtime_v2')
            if v2:engine.archive.add('data_validation_start',dict(validation_id=validation_id,seed=item['instance_seed'],rule_version=item['rule_version']))
            error=None
            try:
                points=generate_coordinates(rule['source'],rule['parameters'],n,
                                            item['instance_seed'],settings['generator_seconds'])
                replay=generate_coordinates(rule['source'],rule['parameters'],n,
                                            item['instance_seed'],settings['generator_seconds'])
                if points!=replay:raise ValueError('generator not reproducible for '+item['id'])
            except BaseException as exc:
                error=type(exc).__name__+': '+str(exc)
                raise
            finally:
                if v2:
                    elapsed=time.monotonic()-started
                    engine.ledger.charge('analysis_seconds',elapsed,phase='generator_submission_validation',validation_id=validation_id)
                    engine.archive.add('data_validation_result',dict(validation_id=validation_id,error=error,wallclock_s=elapsed))
            check_measured_points(item,points)
            check_geometry(item,points)
            save_json(generated,dict(identity=identity,coordinates=points))
            if engine.config.get('console_progress') and ((index+1)%8==0 or index+1==len(plan)):
                print(f'Validate generator | {index+1}/{len(plan)}',flush=True)
        if engine.config.get('exploration_efficiency_v1'):
            from .data import audit_instance_diversity
            audit_instance_diversity(matrices)
        if settings.get('tsp_v12'):
            validate_dynamic_topology(dynamic_geometry)
        return dict(accepted=True,value=value,validated_cases=len(plan))
    return _run(engine,model,'data_designer',payload,root/'agent_task',artifacts,submit,summary,
                dict(settings,tool_max_turns=engine.config.get('tool_max_turns',None if engine.config.get('agent_task_runtime_v2') else 32),
                     tool_timeout_s=engine.config.get('tool_timeout_s',10)),
                data_context=dict(root=root,settings=settings,payload=payload,
                    parent_id=next(cid for cid,c in engine.candidates().items() if c['source_hash']==payload['calibration_source_hash']))
                    if engine.config.get('measured_research_loop_v1') else None)
