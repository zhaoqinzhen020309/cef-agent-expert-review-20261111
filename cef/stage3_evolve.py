"""Unified fixed-development-board search. Run with python -m cef.stage3_evolve."""

import argparse
from bisect import bisect_right
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import time

from .cli import load_env
from .billing import token_usage
from .fce import model_config
from .fce_measurements import Stage3Ledger, measurement_identity, objective, stage3_measurement_profile
from .fce_whitebox_tools import source_complexity
from .ledger import BudgetError, BudgetLedger
from .model import Model
from .stable_selection import ObjectiveAdapter
from .patch import check_source
from .stage3_rules import BLUEPRINT_GUIDE, SCORERS, borda_rank, legal, select_primary
from .stage3_tools import MICRO_EXPERIMENT_GUIDE, Stage3Tools
from .store import Archive, canonical, digest, durable_mkdir, process_lock
from .task_tools import _atomic
from .tasks import TaskAdapter
from .tool_session import MISSING_PROVIDER_REQUEST, MISSING_PROVIDER_RESPONSE, UNKNOWN_TOOL_OUTCOME
from .tool_session import TaskBlocked, ToolSession, ToolSessionError


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_LIMIT = 65536
SECONDS = 60.0
MODES = ('exec_aware', 'blackbox', 'best_of_n')
INITIAL_SOLVERS = 3
COLD_TOOLS = 12
VERSION = 'stage3_v4'
INITIAL_SOURCE_VERSIONS = ('stage3_unified_v2', VERSION)


def stage3_model_config():
    return dict(model_config('thesis'), max_output_tokens=OUTPUT_LIMIT, tool_max_output_tokens=OUTPUT_LIMIT,
                fixed_native_output_limit=True, accept_complete_action_on_length=True, request_timeout_s=240)


class Stage3Materials:
    def __init__(self, task, seed, *, dry_run):
        self.task = TaskAdapter(task)
        self.adapter = ObjectiveAdapter(self.task)
        self.dry_run = dry_run
        self.frozen = None if dry_run else self.task.stage3_frozen_board(seed)
        self.cases = {}
        if self.frozen is not None:
            self.origin = self.frozen['run']
            for cid in self.frozen['board']:
                row = self.frozen['cases'][cid]
                self.cases[cid] = dict(n=row['n'], geometry=row['geometry'], seed=row['seed'],
                                       data_seed=int(cid[:8], 16))
        else:
            self.origin = 'deterministic_synthetic'
            sizes = (4, 5, 6, 7) if dry_run else self.task.stage3_sizes()
            for size in sizes:
                for index in range(16):
                    cid = digest(canonical([task, size, seed, index, dry_run]))
                    self.cases[cid] = dict(n=size, geometry=cid, seed=seed, data_seed=int(cid[:8], 16))

    def instance(self, case):
        row = self.cases[case]
        if self.frozen is not None:
            return self.task.stage3_frozen_instance(case, self.frozen['cases'][case])
        return self.task.stage3_instance(row['n'], row['data_seed'], dry_run=self.dry_run)


class Stage3Budget:
    def __init__(self, archive, total):
        self.archive, self.total = archive, total
        self.receipts = {(r['scope'], r['turn'], r['attempt']): r for r in archive.of('stage3_usage')}
        self.recoveries = {(r['scope'], r['event_seq']): r for r in archive.of('stage3_interruption_recovery')}

    def record(self, scope, usage):
        key = (scope, usage['turn'], usage['attempt'])
        counts = usage['token_usage']
        raw, output, cached = (counts.get(k) for k in ('input_tokens', 'output_tokens', 'cache_hit_tokens'))
        charge = None if raw is None or output is None else raw - (cached or 0) + output
        prior = self.receipts.get(key)
        if prior is not None and (prior['charged_tokens'] is not None or charge is None):
            return
        row = dict(scope=scope, turn=usage['turn'], attempt=usage['attempt'], outcome=usage['outcome'],
                   raw_prompt_tokens=raw, cached_tokens=cached, output_tokens=output,
                   reasoning_tokens=counts.get('reasoning_tokens'), charged_tokens=charge)
        self.archive.add('stage3_usage', row)
        self.receipts[key] = row

    def record_recovery(self, scope, event):
        key = (scope, event['seq'])
        data = event['data']
        row = {k: v for k, v in data.items() if k != 'discarded'}
        if key not in self.recoveries:
            record = dict(row, scope=scope, event_seq=event['seq'], kind=event['kind'])
            self.archive.add('stage3_interruption_recovery', record)
            self.recoveries[key] = record
        if (event['kind'] == 'interrupted_model_recovery' and row['action'] == 'resend'
                and row['request_seq'] is not None):
            self.record(scope, dict(turn=row['turn'], attempt=row['attempt'], outcome='interrupted',
                                    token_usage=row['token_usage']))

    def recover_attempt(self, scope, folder):
        session = Archive(folder / 'session', read_only=True)
        for usage in session.of('model_request_usage'):
            self.record(scope, usage)
        for event in session.records:
            if event['kind'] in ('interrupted_model_recovery', 'interrupted_tool_recovery'):
                self.record_recovery(scope, event)
        # Recover usage already settled by the provider if the host stopped before copying it.
        provider = Archive(folder / 'provider', read_only=True)
        responses = {row['request_seq']: row for row in provider.of('provider_response')}
        boundaries, attempts = [], {}
        for row in session.records:
            data = row['data']
            if (row['kind'] not in ('model_started', 'retry_started')
                    and not (row['kind'] == 'interrupted_model_recovery' and data['action'] == 'resend')):
                continue
            turn = data['turn']
            attempts[turn] = attempts.get(turn, 0) + 1
            if data.get('provider_start_seq') is not None:
                boundaries.append((data['provider_start_seq'], turn, attempts[turn]))
        boundaries.sort()
        starts = [r[0] for r in boundaries]
        for row in provider.records:
            if row['kind'] != 'provider_request':
                continue
            pos = bisect_right(starts, row['seq']) - 1
            if pos < 0:
                raise ValueError('initialization provider request lacks a session receipt')
            _, turn, attempt = boundaries[pos]
            receipt = responses.get(row['seq'], {})
            self.record(scope, dict(turn=turn, attempt=attempt, outcome='archived',
                                    token_usage=receipt.get('token_usage') or token_usage(receipt.get('usage'))))

    def summary(self, *, scope=None, through_turn=None):
        def included(row):
            return (scope is None or row['scope'] == scope) and (
                through_turn is None or row['scope'] != through_turn[0] or row['turn'] <= through_turn[1])

        rows = [r for r in self.receipts.values() if included(r)]
        recoveries = [r for r in self.recoveries.values() if included(r)]
        model = [r for r in recoveries if r['kind'] == 'interrupted_model_recovery']
        interrupted = {(r['scope'], r['turn'], r['attempt']) for r in model if r['action'] == 'resend'}
        unknown = {(r['scope'], r['turn'], r['attempt']) for r in rows if r['charged_tokens'] is None}
        fields = ('raw_prompt_tokens', 'cached_tokens', 'output_tokens', 'reasoning_tokens', 'charged_tokens')
        return dict(requests=len(rows), unknown_usage=len(unknown), interrupted_unknown_usage=len(unknown & interrupted),
                    interrupted_model_recoveries=len(model), interrupted_tool_recoveries=len(recoveries) - len(model),
                    cache_unreported=sum(r['cached_tokens'] is None for r in rows),
                    **{k: sum(r[k] or 0 for r in rows) for k in fields})


class Stage3Session(ToolSession):
    recover_interrupted_models = True
    recover_interrupted_tools = frozenset({'pilot_check', 'evaluate_on_dev', 'whitebox_run'})

    def __init__(self, *args, budget, token_limit, scope=None, ledger=None, request_limit=None,
                 vault=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.budget, self.token_limit, self.ledger = budget, token_limit, ledger
        self.scope = scope or self.archive.root.parent.name
        self.request_limit, self.vault = request_limit, vault
        self._final_paid_reply = False
        self._execute_tool, self.dispatch = self.dispatch, self._dispatch_paid_tool
        for usage in self.archive.of('model_request_usage'):
            self.budget.record(self.scope, usage)
        for event in self.archive.records:
            if event['kind'] in ('interrupted_model_recovery', 'interrupted_tool_recovery'):
                self._after_interruption_recovery(event)

    def _after_interruption_recovery(self, event):
        self.budget.record_recovery(self.scope, event)

    def _record_model_usage(self, started, reply, outcome):
        super()._record_model_usage(started, reply, outcome)
        for usage in self.archive.of('model_request_usage'):
            if usage['turn'] == started['turn']:
                self.budget.record(self.scope, usage)

    def _remaining(self, turn=None):
        through = None if turn is None else (self.scope, turn)
        total = self.budget.summary(through_turn=through)
        if total['unknown_usage'] > total['interrupted_unknown_usage']:
            raise TaskBlocked('unverified paid usage in the run budget')
        remaining = self.budget.total - total['charged_tokens']
        if self.token_limit:
            local = self.budget.summary(scope=self.scope, through_turn=through)
            remaining = min(remaining, self.token_limit - local['charged_tokens'])
        return remaining

    def _check_round_budget(self, started=None):
        remaining = self._remaining()
        if remaining <= 0:
            raise TaskBlocked('paid token budget exhausted')
        if self.ledger is not None and self.ledger.remaining <= 0:
            raise TaskBlocked('case evaluation budget exhausted')
        if self.request_limit is not None and self.budget.summary(scope=self.scope)['requests'] >= self.request_limit:
            raise TaskBlocked('initialization model request limit reached')
        return super()._check_round_budget(started)

    def _consume(self, reply, turn, completed):
        remaining = self._remaining(turn)
        message = reply.get('message')
        calls = message.get('tool_calls') if isinstance(message, dict) else None
        paid_evaluation = reply.get('finish_reason') == 'tool_calls' and isinstance(calls, list) and any(
            isinstance(call, dict) and isinstance(call.get('function'), dict)
            and call['function'].get('name') == 'evaluate_on_dev' for call in calls)
        if remaining < 0 and not paid_evaluation:
            raise TaskBlocked('response exceeded the paid token budget before tool dispatch')
        self._final_paid_reply = remaining <= 0 and paid_evaluation
        try:
            return super()._consume(reply, turn, completed)
        finally:
            self._final_paid_reply = False

    def _dispatch_paid_tool(self, name, args, **kwargs):
        if self._final_paid_reply and name != 'evaluate_on_dev':
            raise ValueError('token budget reached; this paid reply may only complete evaluate_on_dev')
        return self._execute_tool(name, args, **kwargs)

    def _tool_result(self, result, turn):
        limits = [self.max_turns - turn] if self.max_turns is not None else []
        if self.max_tool_calls is not None:
            limits.append(self.max_tool_calls - len(self.archive.of('tool_started')))
        if self.request_limit is not None:
            limits.append(self.request_limit - self.budget.summary(scope=self.scope)['requests'])
        turns = max(0, min(limits)) if limits else None
        result = dict(result, budget_status=dict(turns_remaining=turns,
                      case_evals_remaining=self.ledger.remaining if self.ledger is not None else None,
                      tokens_remaining=max(0, self._remaining(turn))))
        if turns is not None and turns <= 6 and (self.vault is None or not self.vault()):
            result['budget_reminder'] = ('ACTION REQUIRED: No full-board candidate yet. Run pilot_check, then '
                                         'call evaluate_on_dev when the submission criteria are met.')
        return result


class DryRunModel:
    """Deterministic, credential-free exercise of the real tool and session protocol."""

    def __init__(self, config, task, index):
        self.config = config
        source = task.stage3_source(index % 3)
        marker = '    solution = list(solution)\n' * index
        self.source = source.replace('    if observer is not None:', marker + '    if observer is not None:')
        self.blueprint = f'Data structure: dry layout {index}. Search mechanism: dry traversal {index}.'

    def exchange(self, messages, tools, role):
        observations = [json.loads(msg['content']) for msg in messages if msg['role'] == 'tool']
        index = len(observations)
        if index == 0:
            name, args = 'register_solver', dict(source=self.source)
        elif index == 1:
            name, args = 'pilot_check', dict(source_id=observations[0]['source_id'])
        elif index == 2:
            name, args = 'evaluate_on_dev', dict(source_id=observations[0]['source_id'], design_blueprint=self.blueprint)
        else:
            name, args = 'report_blocker', dict(reason='No draft was submitted')
        return dict(finish_reason='tool_calls', usage=dict(prompt_tokens=7, prompt_cache_hit_tokens=2,
                                                          completion_tokens=5),
                    message=dict(role='assistant', content='', tool_calls=[
                        dict(id=f'dry-{index}', type='function', function=dict(name=name, arguments=canonical(args)))]))


class DryRunRunner:
    def case(self, source, adapter, instance, seed, **kwargs):
        value = 1000 + seed % 13 - source.count('    solution = list(solution)')
        observation = dict(objective=value)
        return dict(valid=True, objective=value, seed=seed, error=None, process_cpu_s=0.0,
                    progress=dict(first_feasible=observation,
                    best_observed=observation, checkpoints=[dict(objective=value) for _ in range(4)]))


def _session_state(tools, initialization, *, archive_summary):
    state = dict(dev_cases=len(tools.board), pilot_cases=len(tools.pilot),
                 time_limit_s=tools.ledger.profile['seconds'])
    if initialization:
        state['prior_initial_blueprints'] = [entry['design_blueprint'] for entry in tools.pool.values()]
    if tools.parent is not None:
        state['parent'] = tools.read_source(tools.parent)
        ranking = tools.ranking(tools.pool)
        parent = next(row for row in ranking if row['source_id'] == tools.parent)
        state['parent'][tools.scorer] = parent[tools.scorer]
        state['parent']['effective_scorer'] = parent['effective_scorer']
        if tools.whitebox:
            state['parent'].update(tools.parent_diagnostics())
        if archive_summary:
            state['archive_summary'] = [
                dict(source_id=row['source_id'], score=row[tools.scorer],
                     design_blueprint=tools.pool[row['source_id']]['design_blueprint'])
                for row in ranking]
            state['attempt_history'] = [dict(round=row['round'], **row['attempt'])
                                        for row in tools.archive.of('stage3_round')]
    if tools.whitebox:
        state['dev_case_ids'] = tools.board
    return state


def solver_contract(task):
    access, solution = {
        'tsp': ('D = instance["distance_matrix"]', 'solution is a full city permutation. Minimize closed-tour length.'),
        'fssp': ('p = instance["processing_times"]', 'p[job][machine] is a duration. solution is a full job permutation. '
                 'Minimize makespan.'),
        'cvrp': ('D = instance["distance_matrix"]',
                 'Read instance["coordinates"], instance["demands"] and instance["capacity"] by key. '
                 'solution is a list of nonempty customer routes without depot 0. Serve each customer exactly once '
                 'within route capacity and minimize total distance.'),
    }[task]
    return ('Entry: def solve(instance, time_limit_s, seed, *, observer=None):\n'
            'instance is a plain dict. Matrices are nested lists of numbers. NumPy is available alongside standard '
            'Python compute modules (import numpy as np, then np.asarray(matrix, dtype=np.float64)).\n'
            f'{access}\n'
            'if observer is not None: observer(solution)\n'
            'Call observer with one positional raw feasible solution on the first feasible result and improvements. '
            'Pass the solution directly, without a dict wrapper or keyword arguments. '
            'Return {"solution": solution} even with no observer. ' + solution)


def run_session(root, folder, sources, ledger, pool, budget, args, index, *, parent=None, cold=False,
                scope=None):
    independent = cold or args.mode == 'best_of_n'
    summary = args.mode == 'exec_aware' and not args.disable_archive_summary
    tools = Stage3Tools(sources, Archive(folder / 'research'), ledger, pool, mode=args.mode,
                        parent=parent, cold=cold, independent=independent,
                        whitebox=not args.disable_whitebox, scorer=args.scorer)
    payload = dict(task=ledger.materials.task.task, search_seed=args.search_seed,
                   **_session_state(tools, cold, archive_summary=summary))
    system = ('Design a complete Python solver. Return the best feasible solution. Use only the development '
              'evaluator. Do not specialize to individual case IDs. Submit a design blueprint. '
              + BLUEPRINT_GUIDE + '\n' + solver_contract(ledger.materials.task.task))
    if cold:
        system += (' Build a compact, readable baseline from the task contract. Choose a structurally different '
                   'data structure and search mechanism from every earlier initial blueprint; describe both in register_solver. '
                   'You have at most twelve requests and twelve tool calls, with two distinct candidate pilots. '
                   'Only a legal full-board evaluation completes initialization.')
        if tools.whitebox:
            system += (' Before submitting, use whitebox_run without spending development case quota to check '
                       'NumPy types, boundary legality, and single-case throughput.')
    elif independent:
        system += ' Propose one independent whole program from the empty signature and task contract.'
    else:
        if tools.whitebox:
            system += ' Use the execution evidence to test your design.'
        if summary:
            system += (' Use the measured archive summary and attempt history. '
                       'Call read_source on a historical source ID when its implementation is needed.')
    if tools.whitebox:
        system += '\n' + MICRO_EXPERIMENT_GUIDE
    if parent is not None and not independent and args.mode == 'exec_aware':
        if tools.whitebox:
            system += (' After editing, use whitebox_run without spending case quota to verify correctness '
                       'and throughput gains.')
        system += ' Run pilot_check and call evaluate_on_dev only after a valid pilot strictly outperforms the parent.'
    system += ' Call evaluate_on_dev to submit your final candidate and end the session.'
    config = stage3_model_config()
    if args.dry_run:
        model = DryRunModel(config, ledger.materials.task, index)
    else:
        provider = Archive(folder / 'provider')
        model = Model(config, provider, BudgetLedger(provider, {}, enforce_limits=False))
    max_turns = COLD_TOOLS if cold else 12 if independent else 45
    schemas, max_tool_calls = tools.schemas, max_turns
    saved = Archive(folder / 'session', read_only=True).of('identity')
    if saved:
        # Pending provider receipts identify the original tools and conversation.
        # Enforce the new time bounds through dispatch, even with an older schema.
        system, payload, schemas = (saved[0][field] for field in ('system', 'payload', 'tools'))
        max_tool_calls = saved[0].get('max_tool_calls')
    session = Stage3Session(folder, model, schemas, tools.call, role='initialization' if cold else 'thesis',
                            system=system, payload=payload, max_turns=max_turns, max_tool_calls=max_tool_calls,
                            runtime_v2=True, compact_journal=True, replay_pure_tools=True,
                            retry_truncated=True, length_retry_limit=3, tool_output_max_chars=10000,
                            completion_tools=['evaluate_on_dev', 'report_blocker'],
                            budget=budget, token_limit=args.per_round_tokens, ledger=ledger, vault=tools.vault,
                            request_limit=COLD_TOOLS if cold else None,
                            scope=scope or folder.relative_to(root).as_posix())
    capped = False
    try:
        completed = session.run()
        reason = completed.get('reason', 'finalized') if isinstance(completed, dict) else 'finalized'
    except (TaskBlocked, BudgetError) as error:
        reason = str(error)
    except ToolSessionError as error:
        reason = str(error)
        capped = reason == 'task turn limit reached without accepted submission'
        if not cold and not capped and reason != 'model stopped without submit_candidate':
            raise
    if cold:
        capped = session.tool_limit_reached() or budget.summary(scope=session.scope)['requests'] >= COLD_TOOLS
        if capped and not tools.vault() and tools.complete_cold():
            reason = 'host completed development evaluation at the twelve-step limit'
    elif (capped or session.tool_limit_reached()) and tools.complete_passed_pilot():
        reason += '; host completed a strictly better pilot'
    evaluated = tools.vault()
    attempt = tools.grade(evaluated[0]) if evaluated and not cold else None
    return evaluated, reason, attempt


def _score_source(sources, ledger, sid, blueprint):
    board = list(ledger.materials.cases)
    ledger.evaluate([sid], board)
    return dict(source_id=sid, design_blueprint=blueprint, **source_complexity(sources.read_source(sid)),
                values={cid: objective(ledger.get(sid, cid)) for cid in board})


def _can_open(folder, budget, ledger):
    if (folder / 'session' / 'facts.jsonl').exists():
        return True
    used = budget.summary()
    return (ledger.remaining >= len(ledger.materials.cases)
            and used['unknown_usage'] == used['interrupted_unknown_usage']
            and used['charged_tokens'] < budget.total)


def convergence_point(sources, ledger, budget, pool, scorer):
    usage = budget.summary()
    ranking = borda_rank(pool, ledger.direction, scorer=scorer, history=ledger.historical_objectives())
    inherited = sources.of('stage3_identity')[0].get('init_from', {})
    return dict(wall_s=inherited.get('prior_wall_s', 0.0) + max(0.0, time.time() - sources.records[0]['time']),
                **ledger.cpu_summary(), billed_tokens=usage['charged_tokens'],
                cached_tokens=usage['cached_tokens'], case_evals=ledger.case_evals,
                best_dev_score=ranking[0][scorer] if ranking else None, scorer=scorer)


def valid_initial_entry(entry, ledger):
    if not entry or entry.get('values', {}).keys() != ledger.materials.cases.keys():
        return False
    sid = entry.get('source_id')
    return bool(sid) and all(legal(value) and objective(ledger.get(sid, cid)) == value
                             for cid, value in entry['values'].items())


def next_initial_attempt(folder):
    prefix = folder.name + '_failed_attempt'
    previous = (path.name[len(prefix):] for path in folder.parent.glob(prefix + '*'))
    return 1 + max((int(number) for number in previous if number.isdecimal()), default=0)


def archive_failed_initial(folder, attempt):
    target = folder.with_name(f'{folder.name}_failed_attempt{attempt}')
    if folder.resolve() != folder or target.exists() or target.is_symlink():
        raise ValueError('initialization archive path is linked or already exists')
    folder.rename(target)
    print(f'Initialization | preserved failed attempt at {target}', flush=True)


def run_initial_slot(root, sources, ledger, budget, args, pool, index):
    folder = root / 'initial' / f'{index:02}'
    attempts = 1 if folder.exists() or next_initial_attempt(folder) > 1 else 2
    row = dict(index=index, entry=None, reason='insufficient run budget for another initialization')
    for _ in range(attempts):
        attempt = next_initial_attempt(folder)
        scope = folder.relative_to(root).as_posix()
        if attempt > 1:
            scope += f'#attempt{attempt}'
        entry = None
        if folder.exists():
            prior = Archive(folder / 'research', read_only=True).of('stage3_vault')
            entry = next((r for r in prior if valid_initial_entry(r, ledger)), None)
            session = Archive(folder / 'session', read_only=True)
            failures = session.of('incomplete')
            last_failure = failures[-1]['reason'] if failures else None
            saved_slot = any(row['index'] == index and row.get('attempt') == attempt
                             for row in sources.of('stage3_initial'))
            host_can_finish = last_failure == 'task turn limit reached without accepted submission' and not saved_slot
            terminal = (session.of('submitted') or session.of('blocked') or
                        (last_failure is not None and not host_can_finish and last_failure not in
                         (MISSING_PROVIDER_REQUEST, MISSING_PROVIDER_RESPONSE, UNKNOWN_TOOL_OUTCOME)))
            if entry is not None:
                budget.recover_attempt(scope, folder)
                reason = 'recovered fully measured initialization'
            elif terminal:
                budget.recover_attempt(scope, folder)
                archive_failed_initial(folder, attempt)
                attempt += 1
                scope = f'{folder.relative_to(root).as_posix()}#attempt{attempt}'
        if entry is None:
            if not _can_open(folder, budget, ledger):
                break
            vault, reason, _ = run_session(root, folder, sources, ledger, pool, budget, args, index,
                                           cold=True, scope=scope)
            entry = next((r for r in vault if valid_initial_entry(r, ledger)), None)
        current = dict(pool, **({entry['source_id']: entry} if entry else {}))
        row = dict(index=index, attempt=attempt, entry=entry, reason=reason,
                   budget_point=convergence_point(sources, ledger, budget, current, args.scorer))
        sources.add('stage3_initial', row)
        if entry is not None:
            break
    return row


def _initial_pool(root, sources, ledger, budget, args, legacy_source):
    if legacy_source is not None:
        check_source(legacy_source, stage3=ledger.execution_policy)
        sid = sources.source(legacy_source)
        row = _score_source(sources, ledger, sid, 'Data structure: legacy. Search mechanism: legacy.')
        if not sources.of('stage3_legacy_initial'):
            sources.add('stage3_legacy_initial', dict(source_id=sid, budget_point=
                        convergence_point(sources, ledger, budget, {sid: row}, args.scorer)))
        return {sid: row}, [], True
    previous = {r['index']: r for r in sources.of('stage3_initial')
                if valid_initial_entry(r.get('entry'), ledger)}
    locked = sources.of('stage3_initial_pool')
    if locked:
        rows = locked[0]
        pool = {r['source_id']: previous[r['index']]['entry'] for r in rows if r['source_id'] is not None}
        if any(entry['source_id'] != sid for sid, entry in pool.items()):
            raise ValueError('locked initialization pool changed')
        return pool, rows, True
    pool = {}
    initializations = []
    for index in range(1, INITIAL_SOLVERS + 1):
        row = previous.get(index) or run_initial_slot(root, sources, ledger, budget, args, pool, index)
        entry = row['entry']
        initializations.append(dict(index=index, source_id=entry['source_id'] if entry else None, reason=row['reason']))
        if entry is not None:
            pool[entry['source_id']] = entry
    if pool:
        sources.add('stage3_initial_pool', initializations)
    return pool, initializations, bool(pool)


def _evolve(root, sources, ledger, pool, budget, args):
    rounds = []
    completed = {r['round']: r for r in sources.of('stage3_round')}
    number = 1
    tried = dict.fromkeys(pool, 0)
    stagnation = dict.fromkeys(pool, 0)
    independent = args.mode == 'best_of_n'
    while args.rounds == 0 or number <= args.rounds:
        row = completed.get(number)
        if row is None:
            folder = root / 'rounds' / f'{number:02}'
            if not _can_open(folder, budget, ledger):
                break
            saved = Archive(folder / 'session', read_only=True).of('identity')
            if saved:
                parent = saved[0]['payload'].get('parent', {}).get('source_id')
                if not independent and parent not in pool:
                    raise ValueError('the recorded round parent is not in the eligible pool')
            else:
                parent = None if independent else select_primary(
                    pool, ledger.direction, tried=tried, scorer=args.scorer, history=ledger.historical_objectives(),
                    stagnation=stagnation)
            vault, reason, attempt = run_session(root, folder, sources, ledger, pool, budget, args,
                                                 number + INITIAL_SOLVERS, parent=parent)
            if attempt is None:
                attempt = dict(parent=parent, source_id=None, admitted=False, validation='[NOT SUBMITTED]')
            entry = vault[0] if attempt['admitted'] else None
            current = dict(pool)
            if entry is not None:
                current[entry['source_id']] = entry
            ranked = borda_rank(current, ledger.direction, scorer=args.scorer, history=ledger.historical_objectives())
            leader = ranked[0]['source_id']
            updated_tried = {sid: tried.get(sid, 0) + int(sid == parent) for sid in current}
            row = dict(round=number, parent=parent, entry=entry, delivery=leader, reason=reason,
                       refreshed=entry is not None and entry['source_id'] == leader,
                       attempt=dict(attempt, reason=reason),
                       tried_as_primary_count=updated_tried,
                       budget_point=convergence_point(sources, ledger, budget, current, args.scorer))
        parent, entry = row['parent'], row['entry']
        if parent is not None:
            stagnation[parent] = 0 if entry is not None else stagnation[parent] + 1
        if entry is not None:
            stagnation[entry['source_id']] = 0
        row = dict(row, stagnation=dict(stagnation))
        if number not in completed:
            sources.add('stage3_round', row)
        if entry is not None:
            pool[entry['source_id']] = entry
        tried = row['tried_as_primary_count']
        rounds.append({k: v for k, v in row.items() if k != 'entry'})
        number += 1
    return rounds


def initial_identity(run):
    rows = Archive(run / 'training', read_only=True).of('stage3_identity')
    if len(rows) != 1 or rows[0]['version'] not in INITIAL_SOURCE_VERSIONS or rows[0]['seed_source'] != 'zero':
        raise ValueError('--init-from requires a completed Stage-3 zero-seed initialization')
    return rows[0]


def initial_snapshot(run, material):
    run = run.resolve(strict=True)
    original = initial_identity(run)
    board_hash = digest(canonical(list(material.cases.items())))
    if (original['task'], original['dry_run'], original['board_sha256']) != (
            material.task.task, material.dry_run, board_hash):
        raise ValueError('initialization development board, task or evaluation protocol differs')
    training = Archive(run / 'training', read_only=True)
    boundary = [row for row in training.records if row['kind'] == 'stage3_initial_pool']
    if len(boundary) != 1:
        raise ValueError('source run has no uniquely completed initialization pool')
    cutoff = boundary[0]
    initial_events = [row for row in training.records[:cutoff['seq']] if row['kind'] == 'stage3_initial']
    slots = cutoff['data']
    admitted = {event['data']['index']: event['data']['entry'] for event in initial_events
                if event['data']['entry'] is not None}
    if ([row['index'] for row in slots] != list(range(1, INITIAL_SOLVERS + 1))
            or set(admitted) != set(range(1, INITIAL_SOLVERS + 1))
            or len({row['source_id'] for row in slots if row['source_id']}) != INITIAL_SOLVERS):
        raise ValueError('--init-from requires three legal, distinct initial solvers')
    measurements = [r for r in Archive(run / 'measurements', read_only=True).records if r['time'] <= cutoff['time']]
    identities = [r['data'] for r in measurements if r['kind'] == 'measurement_identity']
    if len(identities) != 1 or not identities[0].get('hardware_tag'):
        raise ValueError('source initialization has no unique measurement identity')
    stamp = identities[0]
    expected = stage3_measurement_profile(dict(original['profile'], hardware_tag=stamp['hardware_tag']), material)
    if stamp != measurement_identity(expected):
        raise ValueError('source initialization hardware, workers, solver seeds or time limit is inconsistent')
    seeds = expected['solver_seed']
    cached, source_ids = {}, set()
    counts = dict(case_launched=0, development=0, diagnostic=0)
    charged_development = 0
    cpu = []
    for event in measurements:
        row = event['data']
        kind = event['kind']
        if kind == 'case_launched':
            if row['case'] not in material.cases or row['kind'] not in ('development', 'diagnostic'):
                raise ValueError('source initialization has an unexpected measurement launch')
            counts['case_launched'] += int(row.get('charged', True))
            counts[row['kind']] += 1
            charged_development += row['kind'] == 'development' and row.get('charged', True)
            source_ids.add(row['source'])
        elif kind == 'measurement':
            cid, sid = row['case'], row['source']
            if cid not in material.cases:
                raise ValueError('source initialization contains a case outside the development board')
            seed = seeds[cid] if isinstance(seeds, dict) else seeds
            if (row['seconds'] != stamp['time_limit_s'] or row['seed'] != seed
                    or row['record'].get('seed', seed) != seed or (sid, cid) in cached):
                raise ValueError('source initialization has an inconsistent development receipt')
            cached[sid, cid] = row['record']
            cpu.append(row['record'].get('process_cpu_s', row['record'].get('cpu_seconds')))
            source_ids.add(sid)
        elif kind == 'diagnostic_measurement':
            cpu.append(row['record'].get('process_cpu_s', row['record'].get('cpu_seconds')))
        elif kind == 'sandbox_execution':
            cpu.append(row.get('process_cpu_s'))
    for slot in slots:
        entry = admitted[slot['index']]
        sid = slot['source_id']
        if (entry['source_id'] != sid or entry['values'].keys() != material.cases.keys()
                or any(not legal(value) or objective(cached.get((sid, cid))) != value
                       for cid, value in entry['values'].items())):
            raise ValueError('source initialization lacks a complete legal development board for ' + str(sid))
        source_ids.add(sid)
    budget_events = [event for event in Archive(run / 'budget', read_only=True).records
                     if event['kind'] in ('stage3_usage', 'stage3_interruption_recovery')
                     and event['data']['scope'].startswith('initial/')]
    billing = {(row['scope'], row['turn'], row['attempt']): row for event in budget_events
               if event['kind'] == 'stage3_usage' for row in [event['data']]}
    interrupted = {(row['scope'], row['turn'], row['attempt']) for event in budget_events
                   if event['kind'] == 'stage3_interruption_recovery' for row in [event['data']]
                   if row['kind'] == 'interrupted_model_recovery' and row['action'] == 'resend'}
    if any(row['charged_tokens'] is None and key not in interrupted for key, row in billing.items()):
        raise ValueError('source initialization has unverified token costs')
    billed = sum(row['charged_tokens'] or 0 for row in billing.values())
    point = initial_events[-1]['data']['budget_point']
    total_cpu = math.fsum(value for value in cpu if value is not None)
    if (billed != point['billed_tokens'] or counts['case_launched'] != point['case_evals']
            or not math.isclose(total_cpu, point['total_solver_cpu_s'])):
        raise ValueError('source initialization receipts disagree with its closing budget')
    for folder in (run / 'initial').glob('*/research'):
        source_ids.update(Archive(folder, read_only=True).of('registered_solver'))
    code = {}
    for sid in sorted(source_ids):
        if len(sid) != 64 or any(char not in '0123456789abcdef' for char in sid):
            raise ValueError('invalid initialization source hash')
        code[sid] = training.read_source(sid)
    normalized = []
    for event in measurements:
        if event['kind'] == 'case_launched':
            row = event['data']
            event = dict(event, data=dict(row, charged=row['kind'] == 'development' and row.get('charged', True)))
        normalized.append(event)
    imported_initials = []
    for event in initial_events:
        data = event['data']
        point_at_slot = data['budget_point']
        charged = sum(row['kind'] == 'case_launched' and row['data']['charged']
                      for row in normalized if row['time'] <= event['time'])
        point_at_slot = dict(point_at_slot, historical_case_evals=point_at_slot.get(
            'historical_case_evals', point_at_slot['case_evals']), case_evals=charged)
        imported_initials.append(dict(event, data=dict(data, budget_point=point_at_slot)))
    metadata = dict(source_dir=str(run), source_ids=[slot['source_id'] for slot in slots],
                    board_sha256=board_hash, measurement_identity=stamp,
                    charged_case_evals=charged_development, diagnostic_case_evals=counts['diagnostic'],
                    historical_case_evals=counts['case_launched'], cached_development=len(cached),
                    billed_tokens=billed, total_solver_cpu_s=total_cpu, prior_wall_s=point['wall_s'],
                    snapshot_sha256=digest(canonical([initial_events, cutoff, measurements, budget_events])))
    return dict(metadata=metadata, training=[*imported_initials, cutoff], measurements=normalized,
                budget=budget_events, code=code)


def install_initial(archive, snapshot):
    if archive.of('stage3_initial_pool'):
        return
    if [row['kind'] for row in archive.records] != ['stage3_identity']:
        raise ValueError('initializations can only be imported before starting a new run')
    for sid, source in snapshot['code'].items():
        _atomic(archive.root / 'sources' / (sid + '.py'), source, durable=True)
    for name in ('budget', 'measurements'):
        rows = snapshot[name]
        journal = ''.join(canonical(dict(row, seq=i)) + '\n' for i, row in enumerate(rows))
        _atomic(archive.root.parent / name / 'facts.jsonl', journal, durable=True)
    # Commit the complete pool only after every reusable receipt exists on disk.
    committed = [*archive.records, *snapshot['training']]
    _atomic(archive.path, ''.join(canonical(dict(row, seq=i)) + '\n' for i, row in enumerate(committed)), durable=True)
    archive.records = Archive(archive.root, read_only=True).records


def init_plan(args, material, profile):
    snapshot = initial_snapshot(args.init_from, material)
    metadata = snapshot['metadata']
    for sid in metadata['source_ids']:
        check_source(snapshot['code'][sid], stage3=dict(allow_scientific=args.allow_scientific))
    stamp = metadata['measurement_identity']
    expected = stage3_measurement_profile(profile, material)
    if stamp != measurement_identity(dict(expected, hardware_tag=stamp['hardware_tag'])):
        raise ValueError('--init-from requires the same case seeds, time limit and worker count')
    if (args.max_case_evals < metadata['charged_case_evals']
            or args.total_token_budget < metadata['billed_tokens']):
        raise ValueError('--init-from starting charges already exceed the supplied budgets')
    return snapshot, stamp == measurement_identity(expected)


def run_evolution(root, args):
    material = Stage3Materials(args.task, args.search_seed, dry_run=args.dry_run)
    legacy = None
    if args.seed_source == 'legacy':
        legacy = material.task.seed_source()
    elif args.seed_source != 'zero':
        legacy = Path(args.seed_source).read_text(encoding='utf-8')
    workers = args.workers
    profile = dict(seed=args.search_seed, workers=workers, seconds=1.0 if args.dry_run else SECONDS)
    sources = Archive(root / 'training')
    identity = dict(version=VERSION, task=args.task, mode=args.mode, dry_run=args.dry_run,
                    profile=profile, seed_source=digest(legacy) if legacy else 'zero',
                    board_sha256=digest(canonical(list(material.cases.items()))), board_origin=material.origin,
                    rounds=args.rounds, per_round_tokens=args.per_round_tokens,
                    total_token_budget=args.total_token_budget, max_case_evals=args.max_case_evals,
                    scorer=args.scorer, disable_whitebox=args.disable_whitebox,
                    disable_archive_summary=args.disable_archive_summary, allow_scientific=args.allow_scientific)
    snapshot = None
    previous = sources.of('stage3_identity')
    if args.init_from is not None:
        inherited = previous[0].get('init_from') if previous else None
        if inherited is not None and inherited['source_dir'] != str(args.init_from.resolve()):
            raise ValueError('cannot change the initialization source of a checkpoint')
        if not sources.of('stage3_initial_pool'):
            snapshot, same_host = init_plan(args, material, profile)
            if not same_host:
                raise ValueError('--init-from measurements require the original hardware stamp')
            if inherited is not None and inherited != snapshot['metadata']:
                raise ValueError('initialization source changed during the import')
            inherited = snapshot['metadata']
        if inherited is None:
            raise ValueError('--init-from requires a fresh destination run')
        identity['init_from'] = inherited
    if not sources.records:
        sources.add('stage3_identity', identity)
    elif previous != [identity]:
        raise ValueError('incompatible Stage-3 run identity; use the original settings or a new directory')
    if snapshot is not None:
        install_initial(sources, snapshot)
    direction = material.task.fitness_metric.get('direction', 'minimize')
    ledger = Stage3Ledger(root, profile, material, sources, args.max_case_evals, direction=direction,
                          allow_scientific=args.allow_scientific)
    if args.dry_run:
        ledger.runner = DryRunRunner()
    locked = sources.of('stage3_delivery')
    if locked:
        return locked[0]
    budget = Stage3Budget(Archive(root / 'budget'), args.total_token_budget)
    pool, initializations, ready = _initial_pool(root, sources, ledger, budget, args, legacy)
    warnings = []
    if legacy is None and len(pool) < INITIAL_SOLVERS:
        warnings.append(f'Valid initializations: {len(pool)}/{INITIAL_SOLVERS}')
        print(f'Initialization warning | {warnings[0]}', flush=True)
    rounds = _evolve(root, sources, ledger, pool, budget, args) if ready else []
    ranking = borda_rank(pool, direction, scorer=args.scorer, history=ledger.historical_objectives())
    tried = rounds[-1]['tried_as_primary_count'] if rounds else {}
    for row in ranking:
        row['tried_as_primary_count'] = tried.get(row['source_id'], 0)
    sid = ranking[0]['source_id'] if ready else None
    usage = budget.summary()
    tally = dict(**usage, total_token_budget=budget.total, max_case_evals=ledger.max_case_evals,
                 token_overage=max(0, usage['charged_tokens'] - budget.total), case_evals=ledger.case_evals,
                  development_measurements=len(ledger.records), diagnostic_measurements=len(ledger.diagnostics),
                  replayed_case_launches=sum(row.get('reused_budget_slot', False)
                                             for row in ledger.archive.of('case_launched')),
                 **ledger.cpu_summary())
    curve = [r['data']['budget_point'] for r in sources.records
             if r['kind'] in ('stage3_initial', 'stage3_legacy_initial', 'stage3_round')]
    result = dict(task=args.task, mode=args.mode, dry_run=args.dry_run, initializations=initializations,
                  initialization_warnings=warnings,
                  rounds=rounds, board_cases=len(material.cases), board_origin=material.origin, ranking=ranking,
                  source_id=sid, status='locked' if ready else 'initialization_incomplete', budget=tally,
                  scorer=args.scorer, disable_whitebox=args.disable_whitebox,
                  disable_archive_summary=args.disable_archive_summary, convergence=curve)
    if 'init_from' in identity:
        result['init_from'] = identity['init_from']
    if ready:
        sources.add('stage3_delivery', result)
    return result


def run_external(root, args, result):
    from runCEFFCE_TSP import EXTERNAL_SEED, test_binding
    from runCEFOvernightV1 import benchmark_metrics
    from .round_benchmark import evaluate_snapshot

    test = test_binding({})
    sid = result['source_id']
    if args.dry_run:
        return dict(status='validated_only', count=len(test['instances']), evaluation_seed=EXTERNAL_SEED)
    source = Archive(root / 'training', read_only=True).read_source(sid)
    out = root / 'external'
    config = dict(solver_time_limit_s=SECONDS, evaluation_workers=args.workers)
    measured = evaluate_snapshot(source, config, test, out / 'by_source' / sid, retry_interrupted=True,
                                 stage3=dict(allow_scientific=args.allow_scientific))
    summary = dict(suite='TSPLIB60', source_id=sid, evaluation_seed=EXTERNAL_SEED, search_seed=args.search_seed,
                   workers=args.workers, seconds=SECONDS, budget=result['budget'],
                   **benchmark_metrics(measured, test))
    _atomic(out / 'summary.json', canonical(summary), durable=True)
    return summary


def run(root, args):
    lock = root / '.stage3.lock'
    training = root / 'training'
    if root.exists() and any(root.iterdir()):
        archive = Archive(training, read_only=True)
        stamp = archive.of('stage3_identity')
        early_start = (lock.is_file() and not archive.records and set(root.iterdir()) <= {lock, training}
                       and (not training.exists() or all(
                           child.name == 'facts.jsonl' or child.name.startswith('torn_tail_')
                           for child in training.iterdir())))
        if not early_start and (len(stamp) != 1 or stamp[0].get('version') != VERSION):
            raise ValueError('Stage-3 requires a new, empty directory or one of its own checkpoints')
    durable_mkdir(root)
    with process_lock(lock):
        result = run_evolution(root, args)
        sid = result['source_id']
        if sid:
            source = Archive(root / 'training', read_only=True).read_source(sid)
            path = root / 'solver.py'
            if path.exists() and digest(path.read_bytes().decode('utf8')) != sid:
                raise ValueError('locked delivery source changed')
            if not path.exists():
                _atomic(path, source, durable=True)
        _atomic(root / 'summary.json', canonical(result), durable=True)
        if args.eval_external and sid:
            result = dict(result, external=run_external(root, args, result))
            _atomic(root / 'summary.json', canonical(result), durable=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, argument_default=argparse.SUPPRESS)
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--mode', choices=MODES)
    parser.add_argument('--per-round-tokens', type=int)
    parser.add_argument('--total-token-budget', type=int)
    parser.add_argument('--max-case-evals', type=int)
    parser.add_argument('--max-output-tokens', type=int, choices=(OUTPUT_LIMIT,))
    parser.add_argument('--seed-source', help='zero, legacy, or the path to one starting solver')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--search-seed', type=int)
    parser.add_argument('--task', choices=('tsp', 'fssp', 'cvrp'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--init-from', type=Path, help='reuse three completed zero-seed initial solvers')
    parser.add_argument('--eval-external', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--disable-whitebox', action='store_true')
    parser.add_argument('--disable-archive-summary', '--disable-blueprint-comp', dest='disable_archive_summary',
                        action='store_true')
    parser.add_argument('--allow-scientific-imports', dest='allow_scientific', action='store_true')
    parser.add_argument('--scorer', choices=SCORERS)
    explicit = vars(parser.parse_args(argv))
    defaults = dict(rounds=0, mode='exec_aware', per_round_tokens=0, total_token_budget=400000,
                    max_case_evals=768, max_output_tokens=OUTPUT_LIMIT, seed_source='zero', workers=8, search_seed=2025,
                    task='tsp', run_dir=None, init_from=None, eval_external=False, dry_run=False, disable_whitebox=False,
                    disable_archive_summary=False, allow_scientific=False, scorer='relative_best')
    source_identity = None
    if 'init_from' in explicit:
        source_identity = initial_identity(explicit['init_from'])
        defaults.update(task=source_identity['task'], workers=source_identity['profile']['workers'],
                        search_seed=source_identity['profile']['seed'],
                        total_token_budget=source_identity['total_token_budget'])
    if explicit.get('run_dir') is not None:
        rows = Archive(explicit['run_dir'] / 'training', read_only=True).of('stage3_identity')
        if len(rows) == 1 and rows[0].get('version') == VERSION:
            saved = rows[0]
            defaults.update({key: saved[key] for key in defaults if key in saved})
            defaults.update(workers=saved['profile']['workers'], search_seed=saved['profile']['seed'])
            if saved.get('init_from'):
                defaults['init_from'] = Path(saved['init_from']['source_dir'])
            if saved['seed_source'] != 'zero':
                frozen = explicit['run_dir'] / 'training' / 'sources' / (saved['seed_source'] + '.py')
                defaults['seed_source'] = str(frozen) if frozen.is_file() else 'legacy'
    args = argparse.Namespace(**(defaults | explicit))
    if args.rounds < 0 or min(args.total_token_budget, args.max_case_evals, args.workers) < 1:
        parser.error('rounds must be nonnegative; budgets and workers must be positive')
    if args.per_round_tokens < 0:
        parser.error('--per-round-tokens must be nonnegative')
    if not 0 <= args.search_seed < 2**32:
        parser.error('search seed must be unsigned 32-bit')
    if args.eval_external and args.task != 'tsp':
        parser.error('the bundled external benchmark is TSPLIB60 and requires --task tsp')
    if args.init_from is not None and args.seed_source != 'zero':
        parser.error('--init-from is incompatible with a manually supplied seed')
    if args.init_from is not None and args.run_dir is not None:
        origin, target = args.init_from.resolve(), args.run_dir.resolve()
        if origin.is_relative_to(target) or target.is_relative_to(origin):
            parser.error('--init-from and --run-dir must name separate run directories')
    if args.dry_run and 'init_from' in explicit:
        material = Stage3Materials(args.task, args.search_seed, dry_run=source_identity['dry_run'])
        profile = dict(seed=args.search_seed, workers=args.workers,
                       seconds=1.0 if source_identity['dry_run'] else SECONDS)
        snapshot, same_host = init_plan(args, material, profile)
        metadata = snapshot['metadata']
        result = dict(status='validated_only', init_from=metadata, same_hardware=same_host,
                      remaining_case_evals=args.max_case_evals - metadata['charged_case_evals'],
                      remaining_tokens=args.total_token_budget - metadata['billed_tokens'],
                      source_id=None, run_dir=str(args.run_dir) if args.run_dir else None)
        if args.eval_external:
            result['external'] = run_external(None, args, result)
    elif args.dry_run and args.run_dir is None:
        with TemporaryDirectory(prefix='cef_stage3_dry_') as folder:
            result = run(Path(folder), args)
    else:
        if not args.dry_run:
            env = ROOT / '.env'
            if env.exists():
                load_env(env)
        if args.run_dir is None:
            output = ROOT / 'experiments'
            output.mkdir(exist_ok=True)
            args.run_dir = Path(mkdtemp(prefix=f'cef_stage3_{args.mode}_s{args.search_seed}_', dir=output))
        root = args.run_dir.absolute()
        if root.resolve() != root:
            parser.error('run directory must be unlinked')
        result = dict(run(root, args), run_dir=str(root))
    print(canonical(result))
    return result


if __name__ == '__main__':
    outcome = main()
    if outcome['status'] != 'validated_only' and (
            not outcome['source_id'] or (outcome.get('external') or {}).get('valid') is False):
        raise SystemExit(1)
