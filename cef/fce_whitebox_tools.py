"""Opt-in tool extension of the standard FCE thesis session."""

import ast
from collections import Counter
import math
from statistics import fmean

from .fce_rules import clean_solver
from .fce_tools import ResearchTools, STR, schemas, unified_diff
from .fce_whitebox_profile import measure_diagnostic
from .fce_whitebox_sandbox import run_script
from .parallel import completed_tasks
from .patch import check_source, compose, digest
from .store import canonical
from .task_tools import _schema
from .worker import SAFE_MODULES


DIAGNOSTIC_POLICY = ('In the prior calibration, over 20% of non-tied 60-second pairs favored the opposite '
                     'solver at 12 seconds. Use diagnostic scripts and '
                     'profiles only for correctness, sign assertions, and line-level bottlenecks. '
                     'Never use their objectives to decide which algorithm is better.')
WITNESS_POLICY = ('Strictly better feasible solutions were observed on these instances without a known optimum, '
                  'using input isomorphisms or an earlier solver from the same lineage. Before editing, '
                  'use get_counterexample_witnesses() in whitebox_run to write your own comparison of instance_deepcopy, '
                  'y_trapped and y_better. Use the parent source and this evidence to test why its search missed '
                  'the better solution. Investigate operator coverage, pruning, diversification or throughput '
                  'as appropriate. Report a concrete observation and implement a general mechanism; never tune to '
                  'a witness ID, exact objective or solution. Use evaluate_candidate to test the change.')


def solver_source_schemas(mode):
    basic = {'register_solver', 'read_source', 'inspect_case', 'checkpoint_context', 'report_blocker'}
    result = [tool for tool in schemas('thesis') if tool['function']['name'] in basic]
    if mode == 'blackbox':
        result = [tool for tool in result if tool['function']['name'] != 'inspect_case']
    edits = dict(type='array', minItems=1, maxItems=32, items=dict(type='object',
                 properties=dict(old=STR, new=STR), required=['old', 'new'], additionalProperties=True))
    return result + [
        _schema('patch_solver', 'Apply disjoint exact old/new replacements to known immutable source. Each old '
                'anchor must occur once. Optional fields such as comment are ignored. '
                'Returns source ID and a bounded unified diff.',
                dict(parent_source_id=STR, edits=edits, description=STR), ['parent_source_id', 'edits', 'description']),
    ]


def race_schemas(*, witnesses=False, mode="exec_aware"):
    result = solver_source_schemas(mode)
    witness_description = (' get_counterexample_witnesses() returns deep copies of strictly improving measured '
                           'solution pairs on their own instances.' if witnesses else '')
    result += [
        _schema('whitebox_run', 'Run restricted Python on eight diagnostic instances only. load_solver(id) '
                'returns source text; get_diag_cases() returns [{id,n,instance}]; '
                'profile_run(id, instance, time_limit_s=2.0, seed=2025) accepts an unchanged diagnostic instance. '
                + DIAGNOSTIC_POLICY + witness_description,
                dict(script=STR, timeout_s=dict(type='number', minimum=0.1, maximum=10)), ['script']),
        _schema('evaluate_candidate', 'Check legality, then run available formal waves. A candidate must finish '
                'the board and pass the same-budget relabel check to enter the vault.',
                dict(source_id=STR, hypothesis=STR), ['source_id', 'hypothesis']),
        _schema('finalize_round', 'Lock the best full-board score, preferring smaller source on a tie.', {}, []),
    ]
    return [tool for tool in result if mode != 'blackbox' or tool['function']['name'] != 'whitebox_run']


def source_complexity(source):
    return dict(source_lines=len(source.splitlines()), ast_nodes=sum(1 for _ in ast.walk(ast.parse(source))))


def ast_hash(source):
    return digest(ast.dump(check_source(source), include_attributes=False))


def verify_solver(source, *, require_observer=True):
    if not isinstance(source, str) or not source.strip() or len(source) > 150000:
        raise ValueError('provide complete Python source')
    tree = clean_solver(source, require_observer=require_observer)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
            if any(name not in SAFE_MODULES for name in names) or getattr(node, 'level', 0):
                raise ValueError(f'line {node.lineno}: import denied')
    return digest(ast.dump(tree, include_attributes=False))


def compose_solver(parent, edits, description, *, require_observer=True, verify=None):
    if (not isinstance(description, str) or not description.strip() or len(description) > 1000 or
            not isinstance(edits, list) or not 1 <= len(edits) <= 32 or any(
                not isinstance(e, dict) or not all(isinstance(e.get(key), str) for key in ('old', 'new'))
                for e in edits)):
        raise ValueError('provide a short description and 1–32 old/new exact replacements')
    replacements = [{'old': e['old'], 'new': e['new']} for e in edits]
    package = dict(parent_hash=digest(parent), single_edit_reason=description,
                   edits=[dict(edit_id='patch', purpose=description, prediction=description,
                               exact_replacements=replacements)])
    candidate = compose(parent, package)['PA']
    key = verify(candidate) if verify is not None else verify_solver(candidate, require_observer=require_observer)
    if key == digest(ast.dump(ast.parse(parent), include_attributes=False)):
        raise ValueError('patch makes no AST change')
    return candidate


def screening_feedback(row):
    progress = row.get('progress', {})
    initial = (progress.get('first_feasible') or {}).get('objective')
    best = (progress.get('best_observed') or {}).get('objective')
    returned = row.get('objective')
    error = row.get('error')
    if row['valid']:
        if best is None:
            error = 'no verified observer solution; report the first feasible solution immediately'
        elif returned > best and not math.isclose(returned, best, rel_tol=1e-12):
            error = 'returned tour worse than verified incumbent'
    return dict(valid=row['valid'] and error is None, error=error, initial_objective=initial,
                best_observed_objective=best, returned_objective=returned)


class SolverSourceTools:
    """Share immutable source registration and exact-anchor patches across tool sessions."""

    require_observer = True

    def _known_source(self, sid):
        if not isinstance(sid, str) or sid not in (set(self.elites) | self.registered):
            raise ValueError('source is outside this diagnostic session')
        return self.archive.read_source(sid)

    def read_source(self, source_id):
        return dict(source_id=source_id, source=self._known_source(source_id))

    def _verify_source(self, source):
        return verify_solver(source, require_observer=self.require_observer)

    def register_solver(self, source):
        key = self._verify_source(source)
        if key in self.sources_by_ast:
            return dict(source_id=self.sources_by_ast[key], duplicate_ast=True, ast_sha256=key)
        sid = self.archive.source(source)
        self.journal.add('registered_solver', sid)
        self.registered.add(sid)
        self.sources_by_ast[key] = sid
        return dict(source_id=sid, duplicate_ast=False, ast_sha256=key)

    def patch_solver(self, parent_source_id, edits, description):
        old = self._known_source(parent_source_id)
        source = compose_solver(old, edits, description, verify=self._verify_source)
        receipt = self.register_solver(source)
        diff = unified_diff(old, source)
        result = dict(receipt, diff=diff[:6000], diff_truncated=len(diff) > 6000)
        record = dict(parent=parent_source_id, description=description, **result)
        if record not in self.journal.of('local_patch'):
            self.journal.add('local_patch', record)
        return result


class WhiteboxTools(SolverSourceTools, ResearchTools):
    def __init__(self, engine, journal, race, parent, reference, *, witnesses=None, opening_relabels=True,
                 mode='exec_aware', pool=()):
        if mode not in ('exec_aware', 'blackbox'):
            raise ValueError('unknown execution feedback mode')
        known = list(dict.fromkeys(sid for sid in (parent, reference, *pool) if sid is not None))
        super().__init__(engine, 'thesis', journal, board=list(race.sizes), parent=parent, elites=known)
        self.mode = mode
        self.reference = reference
        self.race = race
        self.witnesses = witnesses
        self.opening_relabels = opening_relabels
        self.parent_lengths = dict(zip(self.board, self.ledger.objectives(parent, self.board)))
        self.parent_score = race.score(self.parent_lengths)
        self.sources_by_ast = {ast_hash(self.archive.read_source(sid)): sid
                               for sid in dict.fromkeys([parent, *self.elites, *sorted(self.registered)])}

    def call(self, name, args, *, call_id=None):
        if name not in {tool['function']['name'] for tool in race_schemas(witnesses=self.witnesses is not None, mode=self.mode)}:
            raise ValueError('tool not available in this trial')
        return super().call(name, args, call_id=call_id)

    def inspect_case(self, case_id):
        self._cases([case_id], self.references)
        row = self.ledger.get(self.parent, case_id)
        return dict(case=case_id, size=self.race.sizes[case_id], parent_objective=row['objective'],
                    self_regret=row.get('self_regret'), solver_elapsed=row.get('solver_elapsed'),
                    progress=row.get('progress'), frozen_reference=self.race.references[case_id])

    def _diagnostic(self, source, cid, seconds, seed, *, sample, timeout=None, interval=0.002, include_samples=False):
        row = measure_diagnostic(source, self.ledger.adapter, self.materials.instance(cid), seconds,
                                 seed, sample=sample, timeout=timeout, sample_interval_s=interval)
        feedback = dict(case=cid, size=self.race.sizes[cid], **screening_feedback(row),
                    error_location=row['error_location'], leaf_lines=row['leaf_lines'],
                    sample_count=row['sample_count'], solver_elapsed=row['solver_elapsed'],
                    unhit_functions=row['unhit_functions'])
        if include_samples:
            feedback['line_samples'] = row['line_samples']
        return feedback

    def whitebox_run(self, script, timeout_s=10):
        requested = False

        def dispatch(op, args, remaining):
            nonlocal requested
            if op == 'witnesses':
                if self.witnesses is None or args:
                    raise ValueError('counterexample witness capability unavailable')
                requested = True
                return [dict(row, instance_deepcopy=dict(self.ledger.adapter.solver_input(
                    self.materials.instance(row['case_id'])))) for row in self.witnesses]
            if op == 'source':
                return self._known_source(args[0])
            if op == 'cases':
                return [dict(id=cid, n=self.race.sizes[cid], instance=dict(self.ledger.adapter.solver_input(
                    self.materials.instance(cid)))) for cid in self.race.diagnostic]
            sid, cid, seconds, seed = args
            if op != 'profile' or cid not in self.race.diagnostic:
                raise ValueError('diagnostic case inaccessible')
            if remaining < seconds + 0.25:
                raise ValueError('not enough diagnostic wall time for this solve')
            return self._diagnostic(self._known_source(sid), cid, seconds, seed, sample=True, timeout=remaining)

        result = run_script(script, timeout_s, dispatch, allow_witnesses=self.witnesses is not None)
        if requested:
            self.journal.add('witness_access', dict(cases=[row['case_id'] for row in self.witnesses],
                                                   success=result['error'] is None))
        return result

    def _short_batch(self, sid, seconds, sample):
        source = self._known_source(sid)

        def work(cid):
            return self._diagnostic(source, cid, seconds, self.ledger.case_seeds[cid],
                                    sample=sample, interval=0.02, include_samples=sample)
        results = dict(completed_tasks(self.race.screening, work, self.engine.profile['workers']))
        return [results[c] for c in self.race.screening]

    def opening(self):
        prior = self.journal.of('race_opening')
        if prior:
            return prior[-1]
        ref = self.race.references
        parent = self.parent
        goal = self.parent_lengths
        result = dict(parent=dict(source_id=parent, valid=True, log_ratio_pct=self.parent_score['log_ratio_pct']))
        if self.reference is not None:
            lengths = self.ledger.objectives(self.reference, self.board)
            score = self.race.score(dict(zip(self.board, lengths, strict=True)))
            result['reference'] = dict(source_id=self.reference, valid=True, log_ratio_pct=score['log_ratio_pct'])
        if self.mode == 'exec_aware':
            worst = sorted(goal, key=lambda c: (-(goal[c] / ref[c] - 1),
                           -(self.ledger.get(parent, c).get('self_regret') or 0), c))[:8]
            result.update(parent=self.read_source(parent), parent_score=self.parent_score,
                          reference=self.read_source(self.reference) if self.reference is not None else None,
                          weakest_cases=[dict(self.inspect_case(c), regret_pct=100 * (goal[c] / ref[c] - 1))
                                         for c in worst],
                          opening_profile_seconds=4.0, opening_leaf_profile=[
                              {key: value for key, value in row.items() if key != 'line_samples'}
                              for row in self._short_batch(parent, 4.0, True)],
                          diagnostic_ids=self.race.diagnostic, board_sizes=self.race.sizes)
            if self.opening_relabels:
                result['relabel'] = self.ledger.same_budget_relabels(parent, self.race.diagnostic)
        self.journal.add('race_opening', result)
        return result

    def _rankings(self):
        rows = list(self.journal.of('race_vault')) + [dict(source_id=self.parent, **self.parent_score)]
        return {layer: [dict(source_id=r['source_id'], regret_pct=r['per_layer_pct'][layer])
                        for r in sorted(rows, key=lambda r: (r['per_layer_pct'][layer], r['source_id']))]
                for layer in self.race.layer_labels}

    def finalize_round(self):
        from .fce_whitebox_race import choose_delivery

        vault = self.journal.of('race_vault')
        winner = choose_delivery(self.parent, self.parent_score['r_bal_pct'], vault,
                                 parent_complexity=source_complexity(self._known_source(self.parent)))
        value = dict(source_id=winner, parent=self.parent, parent_score=self.parent_score,
                     waves_used=len(self.journal.of('race_wave')), vault=vault, layer_rankings=self._rankings())
        if self.mode == 'blackbox':
            score = next((row for row in vault if row['source_id'] == winner), self.parent_score)
            value = dict(source_id=winner, valid=True, log_ratio_pct=score['log_ratio_pct'])
        return dict(task_completion=dict(accepted=True, value=value))

    def evaluate_candidate(self, source_id, hypothesis):
        from .fce_whitebox_race import WAVE_LIMIT

        if source_id not in self.registered or not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 4000:
            raise ValueError('register a changed solver and provide a concise hypothesis')
        prior = next((r for r in self.journal.of('race_result') if r['source_id'] == source_id), None)
        if prior is not None:
            return self._evaluation_feedback(prior)
        prior_screen = next((r['checks'] for r in self.journal.of('race_screen') if r['source_id'] == source_id), None)
        checks = prior_screen if prior_screen is not None else self._short_batch(source_id, 2.0, False)
        if prior_screen is None:
            self.journal.add('race_screen', dict(source_id=source_id, checks=checks))
        result = dict(source_id=source_id, screening=checks)
        if not all(r['valid'] for r in checks):
            result['status'] = 'failed_screening'
        else:
            result.update(self._race(source_id, hypothesis))
        used = len(self.journal.of('race_wave'))
        result['waves_remaining'] = WAVE_LIMIT - used
        if used >= WAVE_LIMIT:
            result.update(self.finalize_round())
        self.journal.add('race_result', result)
        return self._evaluation_feedback(result)

    def _evaluation_feedback(self, result):
        if self.mode == 'exec_aware':
            return result
        response = dict(source_id=result['source_id'], valid=result['status'] == 'vaulted',
                        log_ratio_pct=(result.get('score') or {}).get('log_ratio_pct'))
        if 'task_completion' in result:
            response['task_completion'] = result['task_completion']
        return response

    def _formal_feedback(self, sid, values, records):
        if self.mode == 'blackbox' or not records:
            return {}
        def mean(items):
            items = [item for item in items if item is not None]
            return fmean(items) if items else None

        def timeline(case):
            row = records[case]
            progress = row.get('progress') or {}
            first = progress.get('first_feasible') or {}
            best = progress.get('best_observed') or {}
            initial = first.get('objective')
            improvements = {}
            for fraction, checkpoint in zip((20, 50, 75, 100), progress.get('checkpoints', ())):
                value = checkpoint.get('objective')
                improvements[str(fraction)] = 100 * (1 - value / initial) if initial and value is not None else None
            return dict(case=case, size=self.race.sizes[case], objective=values[case],
                        parent_objective=self.parent_lengths[case],
                        parent_log_ratio_pct=100 * math.log(values[case] / self.parent_lengths[case]),
                        first_feasible_s=first.get('elapsed_s'), last_improvement_s=best.get('elapsed_s'),
                        improvement_from_first_pct=improvements)

        rows = [timeline(c) for c in values]
        convergence = dict(cases=len(rows), first_feasible_s=mean(row['first_feasible_s'] for row in rows),
                           last_improvement_s=mean(row['last_improvement_s'] for row in rows),
                           improvement_from_first_pct={
                               str(f): mean(row['improvement_from_first_pct'].get(str(f)) for row in rows)
                               for f in (20, 50, 75, 100)})
        worst = sorted(rows, key=lambda row: (-row['parent_log_ratio_pct'], row['case']))[:4]
        profiles = self._short_batch(sid, 4.0, True)
        samples = Counter()
        for row in profiles:
            samples.update({int(line): count for line, count in row.get('line_samples', {}).items()})
        total = sum(samples.values())
        source_lines = self._known_source(sid).splitlines()
        hotspots = [dict(line=line, samples=count, share_pct=100 * count / total,
                         text=source_lines[line - 1][:240])
                    for line, count in sorted(samples.items(), key=lambda item: (-item[1], item[0]))[:8]]
        unhit = [{(f['name'], f['line']) for f in row['unhit_functions']}
                 for row in profiles if 'unhit_functions' in row and row['valid']]
        return dict(convergence=convergence, worst_cases=worst, candidate_hotspots=hotspots,
                    hotspot_sample_interval_s=0.02, hotspot_case_count=len(profiles),
                    hotspot_samples=total, hotspot_failures=[
                        dict(case=row.get('case'), error=row.get('error')) for row in profiles if not row['valid']],
                    unhit_functions=[dict(name=name, line=line) for name, line in sorted(set.intersection(*unhit))]
                    if len(unhit) == len(profiles) and unhit else None)

    def _race(self, sid, hypothesis):
        from .fce_whitebox_race import WAVE_LIMIT

        values, records, looks = {}, {}, []
        for i, wave in enumerate(self.race.waves, 1):
            booked = self.journal.of('race_wave')
            receipt = dict(source_id=sid, wave=i, cases=wave)
            if receipt not in booked:
                if len(booked) >= WAVE_LIMIT:
                    return dict(status='wave_budget_exhausted', looks=looks, **self._formal_feedback(sid, values, records))
                self.journal.add('race_wave', receipt)
            rows = self.ledger.evaluate([sid], wave)[sid]
            invalid = [dict(case=c, error=r.get('error') or 'missing verified observation',
                            error_location=r.get('error_location', [])) for c, r in zip(wave, rows)
                       if not r['valid'] or (r.get('progress') or {}).get('first_feasible') is None
                       or not math.isfinite(r['objective']) or r['objective'] <= 0]
            if invalid:
                return dict(status='failed_formal_execution', errors=invalid, looks=looks,
                            **self._formal_feedback(sid, values, records))
            records.update(zip(wave, rows, strict=True))
            values.update((cid, record['objective']) for cid, record in zip(wave, rows))
            wins = losses = 0
            for cid, value in values.items():
                parent = self.parent_lengths[cid]
                if not math.isclose(value, parent, rel_tol=1e-12):
                    wins += value < parent
                    losses += value > parent
            look = dict(self.race.paired(values, self.parent_lengths), wins=wins, losses=losses,
                        ties=len(values) - wins - losses)
            looks.append(look)
            lower = look['lower_bound_pct']
            if i < len(self.race.waves) and lower is not None and lower > 0:
                return dict(status='early_rejected', looks=looks, **self._formal_feedback(sid, values, records))
        relabel = self.ledger.same_budget_relabels(sid, self.race.diagnostic)
        if len(relabel) != len(self.race.diagnostic):
            raise ValueError('incomplete relabel receipts')
        failures = [row for row in relabel if not (row['original']['valid'] and row['relabeled']['valid'])
                    or row.get('is_distinct_relabel') is False]
        gate = dict(pairs=len(relabel), failed=len(failures), examples=failures)
        feedback = self._formal_feedback(sid, values, records)
        score = self.race.score(values)
        if failures:
            return dict(status='failed_relabel', looks=looks, score=score, relabel=gate, **feedback)
        vault = dict(source_id=sid, hypothesis=hypothesis, **score,
                     **source_complexity(self._known_source(sid)))
        if not any(row['source_id'] == sid for row in self.journal.of('race_vault')):
            self.journal.add('race_vault', vault)
        return dict(status='vaulted', looks=looks, score=vault, relabel=gate,
                    layer_rankings=self._rankings(), **feedback)
