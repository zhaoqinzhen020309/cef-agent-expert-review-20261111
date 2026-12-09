"""Fixed-board Stage-3 tools. The scripted sandbox and paid evaluation share only development inputs."""

import ast
from collections import Counter, defaultdict
from statistics import fmean

from .fce_measurements import CaseBudgetExhausted, objective
from .fce_whitebox_sandbox import MICRO_LIMIT_S, SCRIPT_LIMIT_S, run_script
from .fce_whitebox_tools import SolverSourceTools, solver_source_schemas, source_complexity
from .patch import ExecutionPolicyError, check_source, digest, error_frames
from .stage3_rules import (BLUEPRINT_GUIDE, blueprint_parts, borda_profiles, borda_rank, compare_values,
                           grade_submission, improves, legal, relative_profiles, validate_blueprint)
from .task_tools import _schema


def syntax_shape(source):
    return tuple(type(node).__name__ for node in ast.walk(ast.parse(source)))


COLD_PILOT_LIMIT = 2
MICRO_EXPERIMENT_GUIDE = (
    'whitebox_run is for micro-experiments (at most 3 seconds per solve and 10 seconds per script): '
    'verify data structures and boundary legality, measure iterations per second, and inspect line hotspots. '
    'Do not tune hyperparameters serially or discard designs based on short single-case outcomes. '
    'For solution-quality comparisons use the parallel pilot_check at the full formal time limit. '
    'evaluate_on_dev reuses every completed pilot case.'
)


def stage3_schemas(mode, *, independent=False, cold=False, whitebox=True, seconds=60):
    readable = {'register_solver', 'read_source', 'patch_solver', 'checkpoint_context', 'report_blocker'}
    if independent:
        readable.remove('patch_solver')
    tools = [tool for tool in solver_source_schemas(mode) if tool['function']['name'] in readable]
    string = dict(type='string')
    registration = next(tool['function'] for tool in tools if tool['function']['name'] == 'register_solver')
    registration['parameters']['properties']['design_blueprint'] = string
    registration['description'] += ' Optionally record a short structural design_blueprint for host evaluation.'
    if cold:
        registration['description'] += ' Attach the structural blueprint for host completion at the twelve-step limit.'
    tools.extend([
        _schema('pilot_check', f'Run DEV_CASES[::4] in parallel at the full {seconds:g}s per case; '
                'evaluate_on_dev reuses these exact results. For a pool member, read existing pilot receipts for free.'
                + (' Initialization allows two distinct candidate pilots, including those started by evaluate_on_dev.'
                   if cold else ''),
                dict(source_id=string), ['source_id']),
        _schema('evaluate_on_dev', 'Submit this solver for the full DEV board and end the session. '
                'Previously measured pilot cases are reused. '
                + ('When evolving from a parent, the candidate must strictly improve on a valid pilot. '
                   if mode == 'exec_aware' and not independent else '') + BLUEPRINT_GUIDE,
                dict(source_id=string, design_blueprint=string), ['source_id', 'design_blueprint']),
    ])
    if mode == 'exec_aware' and whitebox:
        tools.extend([
            _schema('inspect_case', 'Read an available source’s measured DEV case, including progress or violation.',
                    dict(case_id=string, source_id=string), ['case_id']),
            _schema('whitebox_run', 'Pre-injected globals (use directly, DO NOT import): DEV_CASES, evaluate_case, '
                    'load_solver, load_solver_module, profile_run. Allowed imports: numpy and standard Python compute '
                    'modules; do NOT import os, sys, io, or importlib. '
                    'DEV_CASES is a list of {id, instance}; each instance '
                    'is a lazy local copy. evaluate_case(instance, solution) validates against the original DEV input. '
                    'load_solver(source_id) returns source text. load_solver_module(source_id) loads its compute-only '
                    'module, including solve and helpers. profile_run(source_id, instance, time_limit_s, seed) '
                    'returns validated progress and sampled leaf lines. ' + MICRO_EXPERIMENT_GUIDE,
                    dict(script=string, timeout_s=dict(type='number', minimum=0.1, maximum=SCRIPT_LIMIT_S)), ['script']),
        ])
    return tools


class Stage3Tools(SolverSourceTools):
    require_observer = False

    def __init__(self, archive, journal, ledger, pool, *, mode, parent=None,
                 cold=False, independent=False, whitebox=True, scorer='relative_best'):
        self.archive, self.journal, self.ledger, self.pool = archive, journal, ledger, pool
        self.mode, self.parent = mode, parent
        self.cold, self.independent = cold, independent
        self.whitebox, self.scorer = mode == 'exec_aware' and whitebox, scorer
        self.board = list(ledger.materials.cases)
        self.pilot = self.board[::4]
        self.elites = [] if independent else sorted(p.stem for p in (archive.root / 'sources').glob('*.py'))
        self.registered = set(journal.of('registered_solver'))
        self.sources_by_ast = {digest(ast.dump(ast.parse(archive.read_source(sid)), include_attributes=False)): sid
                               for sid in dict.fromkeys([*pool, *self.elites, *sorted(self.registered)])}
        self.schemas = stage3_schemas(mode, independent=independent, cold=cold, whitebox=self.whitebox,
                                      seconds=ledger.profile['seconds'])
        self.names = {t['function']['name'] for t in self.schemas}

    def call(self, name, args):
        if name not in self.names:
            raise ValueError('tool unavailable in this mode')
        try:
            return getattr(self, name)(**args)
        except (SyntaxError, ExecutionPolicyError) as exc:
            name_hint = 'diagnostic.py' if name == 'whitebox_run' else 'solver.py'
            return dict(error=dict(type=type(exc).__name__, message=str(exc), line=exc.lineno,
                                   stack=error_frames(exc, source=args.get('script', args.get('source')),
                                                      filename=name_hint)))

    def _verify_source(self, source):
        if not isinstance(source, str) or not source.strip() or len(source) > 150000:
            raise ValueError('provide complete Python source')
        tree = check_source(source, stage3=self.ledger.execution_policy)
        return digest(ast.dump(tree, include_attributes=False))

    def checkpoint_context(self, summary):
        if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 4000:
            raise ValueError('provide a compact summary with evidence and source IDs')
        return dict(context_checkpoint=dict(summary=summary, registered=sorted(self.registered),
                                            verified=[r['source_id'] for r in self.vault()]))

    def register_solver(self, source, design_blueprint=None):
        blueprint = validate_blueprint(design_blueprint) if design_blueprint is not None else None
        result = super().register_solver(source)
        if blueprint is not None and result['source_id'] in self.registered:
            row = dict(source_id=result['source_id'], design_blueprint=blueprint)
            if row not in self.journal.of('registered_blueprint'):
                self.journal.add('registered_blueprint', row)
        return result

    def report_blocker(self, reason):
        if not isinstance(reason, str) or not reason.strip() or len(reason) > 1000:
            raise ValueError('provide a concise blocker')
        return dict(task_completion=dict(accepted=True, value=dict(reason=reason)))

    def vault(self):
        return self.journal.of('stage3_vault')

    def ranking(self, pool):
        return borda_rank(pool, self.ledger.direction, scorer=self.scorer, history=self.ledger.historical_objectives())

    def _check_candidate(self, sid):
        if not isinstance(sid, str) or sid not in self.registered or sid in self.pool:
            raise ValueError('register a new solver before evaluating it')

    def _hotspots(self, sid, records):
        counts = Counter()
        for row in records:
            counts.update((row.get('progress') or {}).get('leaf_samples', {}))
        total = counts.total()
        source = self._known_source(sid).splitlines()
        return [dict(line=int(line), samples=count, share_pct=100 * count / total, source=source[int(line) - 1])
                for line, count in counts.most_common(8) if 1 <= int(line) <= len(source)]

    def _evidence(self, sid, case, row, *, hotspots=True):
        progress = row.get('progress') or {}
        result = dict(case_id=case, valid=row['valid'], objective=row.get('objective'),
                      violation=row.get('error'), stack=row.get('error_location', []),
                      solver_elapsed=row.get('solver_elapsed'),
                      first_objective=(progress.get('first_feasible') or {}).get('objective'),
                      best_observed=(progress.get('best_observed') or {}).get('objective'),
                      quarter_objectives=[x['objective'] for x in progress.get('checkpoints', [])])
        if hotspots:
            result['leaf_hotspots'] = self._hotspots(sid, [row])
        return result

    def parent_diagnostics(self):
        values = self.pool[self.parent]['values']
        relative = (relative_profiles(self.pool, self.ledger.direction, self.ledger.historical_objectives())
                    if self.scorer == 'relative_best' else None)
        quality = (relative or borda_profiles(self.pool, self.ledger.direction))[self.parent]
        if self.scorer == 'raw_mean':
            sign = -1 if self.ledger.direction == 'minimize' else 1
            quality = {cid: sign * value for cid, value in values.items() if legal(value)}
        groups = defaultdict(list)
        for cid, row in self.ledger.materials.cases.items():
            groups[row.get('n')].append(cid)
        by_size, weak_rows = [], []
        for size, cases in groups.items():
            weak = min(cases, key=lambda cid: (quality.get(cid, float('-inf')), cid))
            row = self.ledger.get(self.parent, weak)
            if row is not None:
                weak_rows.append(row)
            objectives = [values[cid] for cid in cases if legal(values[cid])]
            by_size.append(dict(size=size, cases=len(cases), legal_cases=len(objectives),
                                mean_objective=fmean(objectives) if objectives else None,
                                weakest_case=weak, weakest_objective=values[weak],
                                weakest_solver_elapsed=row.get('solver_elapsed') if row else None))
        return dict(by_size=by_size, weak_case_hotspots=self._hotspots(self.parent, weak_rows))

    def inspect_case(self, case_id, source_id=None):
        sid = source_id or self.parent
        self._known_source(sid)
        row = self.ledger.get(sid, case_id)
        if case_id not in self.board or row is None:
            raise ValueError('no measured development receipt for this source and case')
        return self._evidence(sid, case_id, row)

    def pilot_check(self, source_id):
        if isinstance(source_id, str) and source_id in self.pool:
            return dict(self._pilot_feedback(source_id), cached_pool_member=True)
        self._check_candidate(source_id)
        previous = next((r for r in self.journal.of('stage3_pilot') if r['source_id'] == source_id), None)
        if previous is not None:
            return previous['feedback']
        # A prior invocation may have stopped after durably writing an invalid case.
        cached_failure = any(not row['valid'] for cid in self.pilot
                             if (row := self.ledger.get(source_id, cid)) is not None)
        if self.cold:
            started = set(self.journal.of('stage3_pilot_started'))
            if source_id not in started:
                if len(started) >= COLD_PILOT_LIMIT:
                    raise ValueError('initialization pilot budget exhausted (two candidates); reuse a passed pilot')
                if not cached_failure and not self.ledger.available(source_id, self.pilot):
                    raise CaseBudgetExhausted('insufficient budget to complete this pilot')
                self.journal.add('stage3_pilot_started', source_id)
        if not cached_failure:
            self.ledger.evaluate([source_id], self.pilot, stop_on_invalid=True)
        feedback = self._pilot_feedback(source_id)
        self.journal.add('stage3_pilot', dict(source_id=source_id, feedback=feedback))
        return feedback

    def _pilot_feedback(self, source_id):
        measured = [(cid, row) for cid in self.pilot if (row := self.ledger.get(source_id, cid)) is not None]
        invalid = [(cid, row) for cid, row in measured if not row['valid']]
        counts = dict(wins=0, ties=0, losses=0)
        cases = []
        for cid, row in measured:
            parent = self.pool[self.parent]['values'][cid] if self.parent else None
            match = None
            if self.parent:
                match = {1: 'wins', 0: 'ties', -1: 'losses'}[
                    compare_values(objective(row), parent, self.ledger.direction)]
                counts[match] += 1
            cases.append(dict(case_id=cid, result=match, objective=objective(row), parent_objective=parent,
                              quarter_objectives=[x['objective'] for x in (row.get('progress') or {}).get('checkpoints', [])]))
        failures = [self._evidence(source_id, cid, row, hotspots=self.whitebox) for cid, row in invalid]
        feedback = dict(valid=not invalid and len(measured) == len(self.pilot),
                        legal_cases=len(measured) - len(invalid), **counts)
        if failures:
            feedback.update(failure=failures[0], failures=failures)
        if self.whitebox:
            feedback.update(cases=cases, leaf_hotspots=self._hotspots(source_id, [row for _, row in measured]),
                            sample_interval_s=0.02)
        return feedback

    def _pilot_ranking(self, candidates):
        projected = {sid: dict(values={cid: entry['values'][cid] for cid in self.pilot})
                     for sid, entry in self.pool.items()}
        projected.update({sid: dict(values={cid: objective(self.ledger.get(sid, cid)) for cid in self.pilot})
                          for sid in candidates})
        return self.ranking(projected)

    def evaluate_on_dev(self, source_id, design_blueprint):
        return self._evaluate_on_dev(source_id, design_blueprint, 'model')

    def _evaluate_on_dev(self, source_id, design_blueprint, blueprint_origin):
        self._check_candidate(source_id)
        prior = next((r for r in self.vault() if r['source_id'] == source_id), None)
        if prior is not None:
            return self._evaluation_feedback(prior)
        blueprint = validate_blueprint(design_blueprint)
        source = self._known_source(source_id)
        if self.cold:
            parts = blueprint_parts(blueprint)
            for sid, entry in self.pool.items():
                previous = blueprint_parts(entry['design_blueprint'])
                if (blueprint.casefold() == entry['design_blueprint'].casefold()
                        or any(parts[k] == previous.get(k) for k in parts)
                        or syntax_shape(source) == syntax_shape(self.archive.read_source(sid))):
                    raise ValueError('initialization requires a different data structure, search mechanism and AST shape')
        if (not self.cold and blueprint_origin == 'model' and self.parent is not None
                and not self.independent and self.mode == 'exec_aware'):
            pilot = self.pilot_check(source_id)
            if not pilot['valid']:
                return dict(source_id=source_id, valid=False, status='pilot_failed', pilot=pilot)
            measured = {row['source_id']: row for row in self._pilot_ranking([source_id])}
            if not improves(measured[source_id], measured[self.parent], self.scorer, self.ledger.direction):
                return dict(source_id=source_id, valid=True, status='pilot_not_improving', pilot=pilot,
                            message='Candidate did not strictly improve over parent on the 16 pilot cases; '
                                    'refine your algorithm further before calling evaluate_on_dev.')
        if not self.ledger.available(source_id, self.board):
            raise CaseBudgetExhausted('insufficient budget to complete this solver on DEV_CASES')
        if self.cold:
            pilot = self.pilot_check(source_id)
            if not pilot['valid']:
                response = dict(valid=False)
                if self.whitebox:
                    response.update(status='pilot_failed', pilot=pilot)
                return response
        self.ledger.evaluate([source_id], self.board)
        values = {cid: objective(self.ledger.get(source_id, cid)) for cid in self.board}
        if self.cold and not all(map(legal, values.values())):
            failed = [cid for cid, value in values.items() if not legal(value)]
            rejection = dict(source_id=source_id, legal_cases=len(self.board) - len(failed), failed_cases=failed)
            if rejection not in self.journal.of('stage3_cold_dev_rejected'):
                self.journal.add('stage3_cold_dev_rejected', rejection)
            feedback = dict(source_id=source_id, valid=False)
            if self.mode == 'exec_aware':
                feedback.update(status='dev_illegal', legal_cases=rejection['legal_cases'])
            if self.whitebox:
                cid = failed[0]
                feedback['failure'] = self._evidence(source_id, cid, self.ledger.get(source_id, cid))
            return feedback
        entry = dict(source_id=source_id, design_blueprint=blueprint, blueprint_origin=blueprint_origin,
                     **source_complexity(source),
                     values=values)
        self.journal.add('stage3_vault', entry)
        return self._evaluation_feedback(entry)

    def _host_blueprint(self, sid):
        registered = [r['design_blueprint'] for r in self.journal.of('registered_blueprint') if r['source_id'] == sid]
        if registered:
            return registered[-1], 'model_registration'
        for row in reversed(self.journal.of('local_patch')):
            if row['source_id'] == sid:
                try:
                    return validate_blueprint(row['description']), 'model_patch'
                except ValueError:
                    break
        counts = Counter(syntax_shape(self._known_source(sid)))
        blueprint = ('AST containers: ' + ', '.join(f'{k} {counts[k]}' for k in ('List', 'Dict', 'Set', 'Tuple'))
                     + '. AST control: ' + ', '.join(f'{k} {counts[k]}' for k in ('For', 'While', 'If', 'Call')) + '.')
        return blueprint, 'host_ast'

    def complete_cold(self):
        rejected = {r['source_id'] for r in self.journal.of('stage3_cold_dev_rejected')}
        for sid in reversed(self.journal.of('registered_solver')):
            if sid in rejected or not self.ledger.available(sid, self.board):
                continue
            try:
                self._evaluate_on_dev(sid, *self._host_blueprint(sid))
            except ValueError as error:
                self.journal.add('cold_host_rejected', dict(source_id=sid, violation=str(error)))
            if self.vault():
                return sid
        return None

    def complete_passed_pilot(self):
        if self.parent is None or self.vault():
            return None
        candidates = []
        for row in self.journal.of('stage3_pilot'):
            sid = row['source_id']
            if row['feedback']['valid'] and self.ledger.available(sid, self.board):
                candidates.append(sid)
        if not candidates:
            return None
        ranking = self._pilot_ranking(candidates)
        parent = next(row for row in ranking if row['source_id'] == self.parent)
        for row in ranking:
            sid = row['source_id']
            if sid in candidates and improves(row, parent, self.scorer, self.ledger.direction):
                self._evaluate_on_dev(sid, *self._host_blueprint(sid))
                return sid
        return None

    def grade(self, entry):
        contenders = dict(self.pool, **{entry['source_id']: entry})
        return grade_submission(self.ranking(contenders), entry['source_id'], self.parent, scorer=self.scorer,
                                direction=self.ledger.direction, case_count=len(self.board))

    def _evaluation_feedback(self, entry):
        sid = entry['source_id']
        ranking = self.ranking(dict({} if self.independent else self.pool, **{sid: entry}))
        score = next(row for row in ranking if row['source_id'] == sid)
        response = dict(source_id=sid, valid=score['legal_cases'] == len(self.board),
                        **{self.scorer: score[self.scorer]})
        if self.mode == 'exec_aware':
            response.update(status='submitted', legal_cases=score['legal_cases'], rank=ranking.index(score) + 1)
        if not response['valid']:
            response['failures'] = [self._evidence(sid, cid, self.ledger.get(sid, cid), hotspots=self.whitebox)
                                    for cid, value in entry['values'].items() if not legal(value)]
        response['task_completion'] = dict(accepted=True, value=dict(source_id=sid, reason='submitted'))
        return response

    def whitebox_run(self, script, timeout_s=SCRIPT_LIMIT_S):
        def dispatch(op, args, remaining):
            if op == 'case_ids':
                return self.board
            if op == 'source':
                return self._known_source(*args)
            cid = args[1] if op == 'profile' else args[0]
            if cid not in self.board:
                raise ValueError('case outside DEV_CASES')
            if op == 'case':
                return self.ledger.adapter.solver_input(self.ledger.materials.instance(cid))
            if op == 'evaluate':
                try:
                    value = self.ledger.adapter.objective(self.ledger.materials.instance(cid), args[1])
                    return dict(valid=True, objective=value, violation=None)
                except (ValueError, TypeError, OverflowError, IndexError) as exc:
                    return dict(valid=False, objective=None, violation=f'{type(exc).__name__}: {exc}',
                                stack=error_frames(exc))
            sid, _, seconds, seed = args
            self._known_source(sid)
            if (op != 'profile' or type(seconds) not in (int, float)
                    or not 0 < seconds <= MICRO_LIMIT_S or type(seed) is not int or not 0 <= seed < 2**32):
                raise ValueError('profile_run requires a DEV case, 0 < time_limit_s <= 3 seconds and a uint32 seed')
            row = self.ledger.diagnostic(sid, cid, seconds, seed, remaining)
            return self._evidence(sid, cid, row)

        receipt = {}
        try:
            result = run_script(script, timeout_s, dispatch, allow_dev=True, cpu_receipt=receipt,
                                stage3=self.ledger.execution_policy)
        finally:
            if receipt.get('started'):
                self.ledger.archive.add('sandbox_execution', receipt)
        return dict(result, sandbox_cpu_s=receipt.get('process_cpu_s'))
