"""Source-bound research operations; no search policy or numerical scoring here."""
import ast
import copy
import difflib
import json

from .patch import check_source, compose, digest
from .store import canonical
from .task_tools import _schema


def solver_decision(engine, parent_id, source_id, package, *, draft=None):
    """Bind mechanical envelope fields, preserving the Agent's actual edits."""
    from .tool_agents import _registered_source, _validate_planner_submission, validate_algorithm_submission
    if not isinstance(package, dict):
        raise ValueError('package must be an object containing issue, evidence_ids, joint_reason and actual edits')
    parent = engine.candidates().get(parent_id)
    if parent is None:
        raise ValueError('unknown parent_id')
    package = copy.deepcopy(package)
    for key, expected in [('parent_id', parent_id), ('parent_hash', parent['source_hash'])]:
        if key in package and package[key] != expected:
            raise ValueError('package '+key+' does not match the explicit parent')
        package[key] = expected
    validate_algorithm_submission(engine, 'editor', dict(parent_id=parent_id,
        parent_hash=parent['source_hash'], parent_code=engine.archive.read_source(parent['source_hash']),
        edit_count=2), package)
    source = _registered_source(engine, source_id)
    if compose(engine.archive.read_source(parent['source_hash']), package)['PAB'] != source:
        raise ValueError('package edits do not reproduce the submitted source_id')
    decision = dict(draft or {})
    if 'edit_count' in decision and (type(decision['edit_count']) is not int or decision['edit_count'] != 2):
        raise ValueError('complete solver submission requires edit_count=2')
    previous = decision.get('previous_event_update', [])
    if isinstance(previous, str):
        # A free-text note is retained with the decision. Only structured updates edit cards.
        decision['previous_event_note'] = previous
        previous = []
    decision.update(action='revise', parent_or_target_id=parent_id, edit_count=2, issue=package['issue'],
        evidence_ids=decision.get('evidence_ids', package['evidence_ids']), previous_event_update=previous,
        proposed_intents=[dict(edit_id=e['edit_id'], purpose=e['purpose'], prediction=e['prediction'])
                          for e in package['edits']],
        candidate_source_id=source_id, prepared_package=package)
    _validate_planner_submission(engine, decision)
    return decision


def _executable_tree(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(node, clean=False) is not None:
            del node.body[0]
    return ast.dump(tree, include_attributes=False)


def _format_key(source):
    return '\n'.join(line.rstrip(' \t') for line in source.replace('\r\n', '\n').split('\n')).rstrip('\n')


def whole_solver_decision(engine, parent_id, parent_hash, source, hypothesis, evidence_ids, updates=()):
    from .research_progress import candidate_comparisons
    from .tool_agents import _validate_evidence, _validate_planner_submission

    parent = engine.candidates().get(parent_id)
    epochs = engine.archive.of('training_epoch')
    incumbent = epochs[-1]['incumbent_id'] if epochs else None
    if parent_id != incumbent or not parent or not parent['eligibility'] or parent['source_hash'] != parent_hash:
        raise ValueError('Use the measured round incumbent and its exact source hash from task.json.')
    fields = ('question', 'mechanism', 'expected_effect')
    if not isinstance(hypothesis, dict) or set(hypothesis) != set(fields) or any(
            not isinstance(hypothesis[k], str) or not hypothesis[k].strip() for k in fields):
        raise ValueError('hypothesis must give one question, mechanism and expected_effect.')
    if not isinstance(source, str) or not source.strip():
        raise ValueError('Submit a complete Python solver source.')
    check_source(source, require_research=bool(engine.research))
    _validate_evidence(engine, evidence_ids, 'evidence_ids')
    original = engine.archive.read_source(parent_hash)
    if _executable_tree(source) == _executable_tree(original):
        raise ValueError('The candidate must change executable code, beyond formatting, comments or docstrings.')
    source_hash = digest(source)
    direct_receipts = {r['evidence_id'] for r in engine.archive.of('agent_tool_evidence')
                       if r.get('tool') == 'compare_sources'}
    records = [r for r in engine.archive.of('research_comparison') if r.get('artifact_id') in direct_receipts]
    comparisons = candidate_comparisons(records, source_hash, parent_hash, engine.eval_hash,
                                        allow_common_start=True)
    minimum = engine.config.get('min_paired_cases', 4)
    qualifying = [c for c in comparisons if c['compared_with_round_parent'] and c['valid_pairs'] >= minimum]
    if not qualifying:
        # Score the actual measured bytes. AST equality guards whitespace inside
        # strings, which must not count as a formatting-only change.
        key = _format_key(source)
        syntax = ast.dump(ast.parse(source), include_attributes=False)
        parent_source_id = 'source:' + parent_hash
        for record in reversed(records):
            if (record.get('conditions', {}).get('evaluation_hash') != engine.eval_hash
                    or record.get('valid_pairs', 0) < minimum):
                continue
            sides = (record.get('reference_source'), record.get('candidate_source'))
            if parent_source_id not in sides:
                continue
            measured_hash = sides[1 - sides.index(parent_source_id)].split(':', 1)[1]
            if measured_hash == source_hash or measured_hash == parent_hash:
                continue
            measured = engine.archive.read_source(measured_hash)
            if _format_key(measured) != key or ast.dump(ast.parse(measured), include_attributes=False) != syntax:
                continue
            matches = candidate_comparisons(records, measured_hash, parent_hash, engine.eval_hash,
                                            allow_common_start=True)
            valid = [c for c in matches if c['compared_with_round_parent'] and c['valid_pairs'] >= minimum]
            if valid:
                source, source_hash, comparisons, qualifying = measured, measured_hash, matches, valid
                break
    if engine.config.get('require_paired_evidence', True) and not qualifying:
        raise ValueError(f'Run compare_sources on the exact final candidate and round incumbent in this round '
                         f'with at least {minimum} valid, on-time paired training cases, then resubmit.')
    refs = list(dict.fromkeys(evidence_ids + [c['evidence_id'] for c in qualifying]))
    lines = difflib.unified_diff(original.splitlines(keepends=True), source.splitlines(keepends=True),
                                 fromfile=f'parent/{parent_hash}.py', tofile=f'candidate/{source_hash}.py')
    unified_diff = ''.join(line if line.endswith('\n') else line + '\n\\ No newline at end of file\n'
                           for line in lines)
    submission = dict(parent_id=parent_id, parent_hash=parent_hash, source_hash=source_hash,
                      evaluation_hash=engine.eval_hash, hypothesis=hypothesis, evidence_ids=refs,
                      unified_diff=unified_diff, diagnostic_comparisons=comparisons)
    decision = dict(action='revise', parent_or_target_id=parent_id, candidate_source_id='source:' + source_hash,
                    issue=hypothesis['question'], evidence_ids=refs, previous_event_update=list(updates),
                    solver_submission=submission)
    _validate_planner_submission(engine, decision)
    engine.archive.source(source)
    return decision


def _enable_whole_solver_submission(engine, tools):
    ordinary = next(schema['function'] for schema in tools.schemas if schema['function']['name']=='submit_candidate')
    ordinary['description'] += ' Use submit_solver_candidate, not this tool, to deliver a complete solver.'
    def submit_solver_candidate(parent_id, parent_hash, hypothesis, evidence_ids, source=None, source_id=None,
                                previous_event_update=()):
        try:
            if (source is None) == (source_id is None):
                raise ValueError('Supply exactly one of source or source_id.')
            if source_id is not None:
                kind, source = tools._material(source_id)
                if kind != 'text':
                    raise ValueError('source_id must identify a Python source artifact.')
            decision = whole_solver_decision(engine, parent_id, parent_hash, source, hypothesis,
                                             evidence_ids, previous_event_update)
        except (ValueError, TypeError, KeyError, SyntaxError, OSError) as error:
            return dict(ok=False, accepted=False, error=f'{type(error).__name__}: {error}',
                        validation_errors=getattr(error, 'validation_errors', []))
        content = canonical(decision)
        saved = tools._write('submissions/' + digest(content)[:24] + '.json', content)
        return dict(ok=True, accepted=True, value=decision, receipt=saved,
                    task_completion=dict(accepted=True, value=decision))

    tools.solver_submitter = submit_solver_candidate
    text = {'type': 'string', 'minLength': 1}
    fields = ('question', 'mechanism', 'expected_effect')
    tools.schemas.append(_schema('submit_solver_candidate',
        'Submit one complete solver and a single coherent hypothesis. Supply the measured incumbent ID and hash, '
        'inline source or a registered/workspace Python source ID, the hypothesis, and actual evidence IDs. '
        'When paired evidence is required, use compare_sources on the exact source and incumbent first.',
        dict(parent_id=text, parent_hash=text, source=text, source_id=text,
             hypothesis=dict(type='object', properties={key: text for key in fields},
                             required=list(fields), additionalProperties=False),
             evidence_ids=dict(type='array', items=text),
             previous_event_update=dict(type='array', items={'type': 'object'})),
        ['parent_id', 'parent_hash', 'hypothesis', 'evidence_ids']))
    tools.schemas[-1]['function']['parameters']['oneOf'] = [
        {'required': ['source']}, {'required': ['source_id']}]


def inspect_cases(materials, instance_ids=None, candidate_id=None, training_group=None):
    from .instance_refs import matrix_shape

    cases = materials['training_cases.json']['value']
    records = materials['training_records.json']['value']
    metric = materials.get('evaluation_contract.json', {}).get('value', {}).get('fitness_metric', {})
    relative = metric.get('name') == 'mean_relative_length_to_fixed_baseline_pct'
    score_field = 'relative_length_pct' if relative else 'gap_pct'
    known = {c['id'] for c in cases}
    if instance_ids is not None:
        if (not isinstance(instance_ids, list) or not instance_ids or
                any(not isinstance(i, str) for i in instance_ids) or
                len(set(instance_ids)) != len(instance_ids) or not set(instance_ids) <= known):
            raise ValueError('instance_ids must be unique known training IDs; unknown or empty selection')
    if candidate_id is not None and candidate_id not in {r['candidate_id'] for r in records}:
        raise ValueError('unknown measured candidate_id')
    if training_group not in (None, 'original', 'supplement'):
        raise ValueError('training_group must be original or supplement')
    geometries = {r['instance_id']:r.get('geometry') for r in
                  materials.get('data_observations.json', {}).get('value', {}).get('cases', [])}
    observations = {}
    for r in records:
        if candidate_id is not None and r['candidate_id'] != candidate_id:
            continue
        observation = dict(
            candidate_id=r['candidate_id'], valid=r['valid'], objective=r.get('objective'),
            elapsed_s=r.get('elapsed'),
            error=r.get('error'),
            observation_id=r.get('observation_id', r.get('execution_id')),
            evaluation_hash=r.get('config_hash'), solver_seed=r.get('seed'))
        observation[score_field] = r.get('fitness') if r['valid'] else None
        observations.setdefault(r['instance_id'], []).append(observation)
    selected = []
    for c in cases:
        group = c.get('training_group', 'original')
        if instance_ids is not None and c['id'] not in instance_ids:
            continue
        if training_group is not None and group != training_group:
            continue
        selected.append(dict(id=c['id'], n_cities=matrix_shape(c['instance'], 'distance_matrix')[0],
            training_group=group, panel_role=c.get('panel_role','original'),
            solver_seed=c.get('solver_seed', c.get('seed')),
            generator_seed=c.get('generator_seed'), reference=c.get('reference'),
            training_baseline=c.get('training_baseline'),
            geometry=geometries.get(c['id']), observations=observations.get(c['id'], [])))
    return dict(ok=True, cases=selected, count=len(selected), fitness_metric=metric,
                unit=('relative_length_pct is path-length difference percent to fixed baseline, not optimality gap' if relative else 'gap_pct is percentage gap'),
                scope='Existing training observations only; no new executions or causal attribution')


def tool_observation(tools, name, result):
    """Trim execution plumbing and tours, retaining complete raw results by ID."""
    if name not in ('run_python', 'compare_sources', 'continue_comparison',
                    'run_solver_experiment', 'measure_data_candidate', 'run_experiment_batch'):
        return result
    omitted = {'solution', 'initial_solution', 'trace', 'observed_repeats', 'source_sha256'}
    def concise(value):
        if isinstance(value, list):
            return [concise(v) for v in value]
        if not isinstance(value, dict):
            return value
        out = {k:concise(v) for k,v in value.items() if k not in omitted}
        if 'report' in out and 'cases' in out and isinstance(out['report'], dict):
            out['report'] = {k:v for k,v in out['report'].items() if k != 'cases'}
        return out
    observation = concise(result)
    if observation != result:
        observation['full_result_artifact'] = tools.store_context_result(canonical(result))
    return observation


def enable_workflow_tools(engine, tools, role):
    tools.training_inspector = lambda **args: inspect_cases(tools.artifacts, **args)
    tools.schemas.append(_schema('inspect_training_cases',
        'Retrieve measured training results joined to instance identity, city count and available geometry. '
        'No dense matrices, no new execution. Optional instance_ids, candidate_id and training_group filter exact observations.',
        {'instance_ids':{'type':'array','items':{'type':'string'},'minItems':1,'uniqueItems':True},
         'candidate_id':{'type':'string'},'training_group':{'type':'string','enum':['original','supplement']}}, []))
    if role != 'planner':
        return
    if engine.config.get('solver_submission_v1'):
        _enable_whole_solver_submission(engine, tools)
        return
    ordinary = next(schema['function'] for schema in tools.schemas
                    if schema['function']['name'] == 'submit_candidate')
    ordinary['description'] += (' A revise decision with candidate_source_id and a complete prepared_package '
                                'uses the same exact-source validation as submit_solver_candidate.')
    def submit_solver_candidate(parent_id, source_id, package):
        # Freeze the exact attempted envelope before any validation can reject it.
        raw = dict(parent_id=parent_id, source_id=source_id, package=package)
        raw_path = 'submissions/solver_attempt_' + digest(canonical(raw))[:24] + '.json'
        tools._write(raw_path, canonical(raw))
        receipt = dict(tools.store_validation_result(raw), path=raw_path)
        try:
            decision = solver_decision(engine, parent_id, source_id, package)
        except (ValueError, TypeError, KeyError, SyntaxError, AssertionError) as error:
            result = dict(ok=False, accepted=False, error=type(error).__name__+': '+str(error),
                receipt=receipt, validation_errors=getattr(error, 'validation_errors', [dict(
                    field='package', value=package, rule=str(error))]))
            result['validation_receipt'] = tools.store_validation_result(result)
            return result
        result = tools._submit(content=canonical(decision))
        result['attempt_receipt'] = receipt
        return dict(result, task_completion=result)
    tools.solver_submitter = submit_solver_candidate
    replacement = dict(type='object', properties={'old':{'type':'string'},'new':{'type':'string'}},
                       required=['old','new'], additionalProperties=False)
    edit = dict(type='object', properties={'edit_id':{'type':'string','enum':['A','B']},
        'purpose':{'type':'string'},'prediction':{'type':'string'},
        'exact_replacements':{'type':'array','items':replacement,'minItems':1}},
        required=['edit_id','purpose','prediction','exact_replacements'],additionalProperties=False)
    tools.schemas.append(_schema('submit_solver_candidate',
        'Submit an implemented complete solver and its actual two-intent modification package directly to formal evaluation. '
        'source_id is the registered source returned by write_file. Host binds parent_id/hash, checks that A+B exactly reproduces '
        'source_id and validates the existing submission contract. Accepted submission ends this Planner task and bypasses Editor. '
        'Use ordinary submit_candidate for a plan requiring Editor implementation.',
        {'parent_id':{'type':'string'},'source_id':{'type':'string'},'package':{
            'type':'object','properties':{'package_id':{'type':'string'},'issue':{'type':'string'},
            'joint_reason':{'type':'string'},'evidence_ids':{'type':'array','items':{'type':'string'}},
            'edits':{'type':'array','items':edit,'minItems':2,'maxItems':2}},
            'required':['package_id','issue','joint_reason','evidence_ids','edits'],'additionalProperties':False}},
        ['parent_id','source_id','package']))
