"""Checkpointed Thesis → Antithesis → Synthesis → Frontier controller."""
from pathlib import Path

from .fce_measurements import SyntheticTSP, TrainingLedger, convergence, objective
from .fce_rules import compare, promotion, frontier_board, select_elites
from .fce_tools import ResearchTools, schemas
from .ledger import BudgetLedger
from .model import Model
from .store import Archive
from .tool_session import RoundRequestBudget, TaskBlocked, ToolSession, ToolSessionError


DEFAULT_PROFILE = dict(protocol='fce_tsp_elite_archive_v1', seed=2025, city_range=[100, 1000],
                       seconds=60.0, workers=8, capacity=64, rounds=4, min_pairs=8,
                       anti_count=12, anti_losses=8, witnesses=8, protection_cap=32,
                       frontier_min=8, frontier_max=16,
                       turns=dict(cold=22, thesis=35, antithesis=22, synthesis=28, frontier=22))

UNIFORM_FALLBACK = """import random
def generate(n_cities, seed, parameters):
    rng = random.Random(seed)
    return [(rng.random(), rng.random()) for _ in range(n_cities)]
"""

BASE_PROMPT = (
    'You are part of a falsification-driven solver research loop. Work through native tools, '
    'one large measurement per response. Training is exclusively locally generated material. '
    'No external benchmarks or known benchmark coordinates. Report a blocker only with concrete evidence. '
    'Keep each requested solver change centered on one mechanism. The host owns seeds, legality, timing, '
    'closed-tour scoring and promotion. Do not tune to case IDs, seeds or measured reference values.'
)
PROMPTS = {
    'cold': (
        'Read the frozen seed and design your own varied, plausible generator pool across the allowable log size span. '
        'Avoid degenerate shapes or families that are always trivial under relabeling. You choose sizes, '
        'families and counts. Use generate_cases then submit_candidate with your chosen distinct case IDs. '
        'Use audit_cold_batch when uncertain whether sizes span the domain or a family is always trivial. '
        'Your deliverable is the board.'
    ),
    'thesis': (
        'Diagnose the incumbent and improve its full source. Choose a representative subset of the current board, '
        'compare your registered draft to the incumbent and use whole_solver_decision with winning evidence. '
        'Require negative mean signed log ratio and strictly more wins than losses. '
        'Remove dead code. Do not suppress computation errors. Use full-board feedback to revise if the first submission fails. '
    ),
    'antithesis': (
        'White-box falsification: inspect both sources and their diff for a concrete new assumption or cost. '
        'Write generators; each generate_cases call proposes a same-distribution batch with the required size count. '
        'Measure every promising batch with measure_counterexamples. The direct parent is the only reference '
        'on every case, so regressions isolate this draft change; log(new/old) is positive on a regression. '
        'Find a batch with >0.15% average regression and at least the specified minimum losses. '
        'Submit a concise observed mechanism, including the strongest tested result, then stop. '
    ),
    'synthesis': (
        'Use the strongest positive cases and the confirmed counterexample, including paired convergence. '
        'Repair and simplify the mechanism so it runs only where justified, without sacrificing its board gains. '
        'Use compare_sources on distinct witness and non-witness cases according to the stated quotas, then whole_solver_decision. Witnesses use frozen references. '
        'On the full board the result must beat the original incumbent, and on the witness batch mean '
        'regression must be <=0.05%. Preserve or improve aggregate win count. '
    ),
    'frontier': (
        'Design new legal families that challenge current champion convergence. Measure their observed '
        'hardness with measure_frontier. It combines observed late improvement and, when needed, sensitivity to relabeling. '
        'Submit after measuring enough eligible fresh instances. The host selects the highest observed regrets. '
    ),
}
OBSERVER_PROMPT = (
    'The complete module defines solve(instance, time_limit_s, seed, *, observer=None) returning '
    '{"solution": a permutation of all cities}. Read distances from instance["distance_matrix"]. '
    'When observer is provided, call observer(route) on your first feasible tour and each improved incumbent, '
    'including when a new best is found by a different phase. Return your best tour. If helpful also report '
    'observer(event="phase_end", stage="search", iterations=actual_count). '
    'Use observer only to report, never as a signal to change your algorithm.'
)


def model_config(role, *, smoke=False):
    algorithm = role in ('thesis', 'synthesis')
    return dict(model_snapshot='deepseek-flash', endpoint='https://api.deepseek.com',
                api_key_env='apikey', provider='deepseek', route='direct', wire_api='chat_completions',
                model_sampling=(dict(reasoning_effort='high', thinking=dict(type='enabled'))
                                if algorithm else dict(thinking=dict(type='disabled'))),
                request_timeout_s=30 if smoke else 600, max_output_tokens=8192 if smoke else 65536,
                stop_rule='iterations', compact_native_requests=True, console_progress=True)


class FCE:
    def __init__(self, root, profile, seed_source, model_factory=None, *, material_factory=SyntheticTSP):
        self.root = Path(root)
        self.archive = Archive(self.root / 'training')
        self.profile = profile
        self.round = 0
        self.seed = self.archive.source(seed_source)
        self.materials = material_factory(root, profile, self.archive)
        self.ledger = TrainingLedger(root, profile, self.materials, self.archive, allow_empty_worker_change=True)
        self.model_factory = model_factory or self._model

    def _model(self, role, archive):
        return Model(model_config(role), archive, BudgetLedger(archive, {}, enforce_limits=False))

    def _stage(self, role, payload, *, board, parent, elites, draft=None, witness=None, protected=(), previous=()):
        root = self.root / 'rounds' / f'{self.round:02}' / role
        journal = Archive(root / 'research')
        tools = ResearchTools(self, role, journal, board=board, parent=parent, elites=elites,
                              draft=draft, witness=witness, protected=protected, previous=previous)
        summary = journal.of('outcome')
        if summary:
            return summary[-1], tools
        context = dict(contract=self.materials.contract, solver_seconds=self.profile['seconds'],
                       seed=self.profile['seed'], parent=parent, state=payload)
        cap = self.profile['turns'][role]
        print(f'Round {self.round} | {role} | max_model_requests={cap}', flush=True)
        model = self.model_factory(role, Archive(root / 'provider'))
        budget = RoundRequestBudget(Archive(root / 'budget'), self.round + 1,
                                    'algorithm' if role in ('thesis', 'synthesis') else 'data', cap)
        system = BASE_PROMPT + ' ' + PROMPTS[role]
        if role in ('thesis', 'synthesis'):
            system += ' ' + OBSERVER_PROMPT
        session = ToolSession(root, model, schemas(role), tools.call, role=role, system=system,
                              payload=context, max_turns=cap, runtime_v2=True,
                              round_budget=budget, completion_tools=['whole_solver_decision'],
                              compact_journal=True, replay_pure_tools=True,
                              dispatch_call_id=True, retry_truncated=True)
        try:
            result = dict(delivery=session.run())
        except TaskBlocked as exc:
            result = dict(blocker=str(exc))
        except ToolSessionError as exc:
            if str(exc) != 'task turn limit reached without accepted submission':
                raise
            result = dict(blocker=str(exc))
        journal.add('outcome', result)
        return result, tools

    def step(self, number):
        self.round = number
        completed = self.archive.of('round')
        if number < len(completed):
            return completed[number]
        if number != len(completed):
            raise ValueError('run the previous FCE step first')
        result = self._cold() if not number else self._round(completed)
        self.archive.add('round', result)
        print(f'Round {number} complete | champion={result["champion"]} | '
              f'board={len(result["board"])} | protected={len(result["protected"])}', flush=True)
        return result

    def _cold(self):
        outcome, _ = self._stage('cold', dict(seed_source=self.archive.read_source(self.seed),
                                             capacity=self.profile['capacity']),
                                 board=[], parent=self.seed, elites=[self.seed])
        if 'delivery' not in outcome:
            raise RuntimeError(f'cold start has no valid board: {outcome}')
        board = outcome['delivery']['cases']
        self.ledger.evaluate([self.seed], board)
        if any(v is None for v in self.ledger.objectives(self.seed, board)):
            raise RuntimeError('frozen seed failed on cold board; see measurement ledger')
        self.ledger.measure_relabels(self.seed, board)
        return dict(round=0, board=board, protected=[], champion=self.seed, candidates=[])

    def _feedback(self, board, parent, protected):
        self.ledger.measure_relabels(parent, board)
        rows = []
        for case in self.materials.describe(board):
            cid = case['id']
            record = self.ledger.get(parent, cid)
            base = self.ledger.get(self.seed, cid)
            value, ref = objective(record), objective(base)
            rows.append(dict(case, protected=cid in protected, seed_length=ref,
                             relative_pct=100*(value/ref-1) if value is not None else None,
                             **convergence(record), **self.ledger.difficulty(parent, cid)))
        return rows

    def _formal(self, sid, board, parent, protected, witness=None):
        self.ledger.evaluate([sid, parent, self.seed], board)
        extra = None
        if witness:
            cases = witness['cases']
            self.ledger.evaluate([sid], cases)
            extra = dict(origin=witness['origin'], new=self.ledger.objectives(sid, cases),
                         old=witness['reference_objectives'])
        decision = promotion(self.ledger.objectives(sid, board), self.ledger.objectives(parent, board),
                             self.ledger.objectives(self.seed, board),
                             [i for i, cid in enumerate(board) if cid in protected], extra)
        missing = [cid for cid in dict.fromkeys(board + (witness['cases'] if witness else []))
                   if self.ledger.get(sid, cid)['self_regret'] is None]
        decision['complete_board'] = 'board' in decision and not set(missing).intersection(board)
        if missing:
            decision['failed_checks'].append('legal_early_observations')
            decision.update(accepted=False, reason='missing legal early convergence evidence',
                            missing_early_observation=missing)
        return decision

    def _historical_context(self, completed):
        evidence = []
        replays = {row['round']: row.get('counterexample') for row in self.archive.of('archive_bootstrap')}
        for row in completed[1:]:
            replay = replays.get(row['round'])
            batches = (replay if replay.get('confirmed') else None) if replay is not None else row.get('counterexample')
            evidence.append(dict(round=row['round'], champion=row['champion'],
                                 thesis=row['stages']['thesis'].get('delivery', {}).get('hypothesis'),
                                 synthesis=row['stages'].get('synthesis', {}).get('delivery', {}).get('hypothesis'),
                                 confirmed_counterexample=(dict(cases=batches['cases'],
                                     mean_pct=batches['mean_pct'], probe_refs=batches['references'])
                                     if batches else None),
                                 interpretation=row['stages'].get('antithesis', {}).get('delivery'),
                                 blockers={stage: r['blocker'] for stage, r in row['stages'].items() if 'blocker' in r},
                                 outcomes={stage: {k: r.get(k) for k in ('reason', 'candidate_score_pct',
                                              'parent_score_pct', 'protected_regression_pct', 'accepted', 'failed_checks')}
                                           for stage, r in row['tests'].items()},
                                 candidates=row.get('candidate_outcomes', []),
                                 reason=row['reason']))
        return evidence

    def _round(self, completed):
        old = completed[-1]
        selection = old.get('selection')
        bootstrap = self.archive.of('archive_bootstrap')
        if selection is None and bootstrap and bootstrap[-1]['round'] == old['round']:
            selection = bootstrap[-1]['selection']
        prior = selection or dict(champion=old['champion'], next_parent=old['champion'], complement=None,
                                  ranking=[], stagnation_count={})
        board, protected, parent = old['board'], set(old['protected']), prior['next_parent']
        evolved = list(prior['ranking'])
        elites = [self.seed, *evolved]
        previous = list(dict.fromkeys(sid for row in completed for sid in row['candidates']))
        common = dict(board=board, parent=parent, elites=elites, protected=protected, previous=previous)
        history = self._historical_context(completed)
        context = dict(incumbent_source=self.archive.read_source(parent), history=history,
                       observations=self._feedback(board, parent, protected),
                       min_valid_probe_pairs=self.profile['min_pairs'],
                       delivery_champion=prior['champion'], expansion_parent=parent)
        complement = prior['complement']
        if complement is not None:
            context['complementary_elite'] = dict(source_id=complement, source=self.archive.read_source(complement))
        states, tests, candidates = {}, {}, []
        states['thesis'], thesis = self._stage('thesis', context, **common)
        candidates.extend(r['candidate'] for r in thesis.journal.of('formal_result'))
        delivery = states['thesis'].get('delivery') or {}
        champion, reason, witness = prior['champion'], 'no eligible draft', None
        proposal = None
        admissions = []

        if delivery.get('status') == 'accepted_board':
            proposal = delivery
            draft = proposal['source_id']
            admissions.append(draft)
            tests['thesis'] = proposal['formal']
            if parent == self.seed:
                champion, reason = draft, 'accepted board; seed parent skips external falsification'
            else:
                champion, reason, witness = self._falsify(proposal, context, common, states)
        elif thesis.best_split_draft:
            proposal = thesis.best_split_draft
            tests['thesis'] = proposal['formal']
            witness = self._in_board_witness(board, parent, proposal['formal']['board'])
            reason = 'split draft requires repair of observed board regressions'
        elif candidates:
            tests['thesis'] = candidates[-1]['formal']
            reason = 'no acceptable full-board candidate'

        if witness is not None:
            draft = proposal['source_id']
            ranked = sorted(zip(proposal['formal']['board']['delta'], board))
            positive = [cid for delta, cid in ranked if delta < 0][:8]
            req_neg = min(4, len(witness['cases']))
            paired = self._witness_traces(witness, draft, parent)
            traced_positive = {cid: {sid: convergence(self.ledger.get(sid, cid))
                                    for sid in (draft, parent)} for cid in positive}
            input_synth = dict(context, positive_cases=positive, counterexample=witness,
                               draft_source=self.archive.read_source(draft), draft_source_id=draft,
                               diff=proposal['diff'], falsification=states.get('antithesis'),
                               paired_traces=paired, positive_traces=traced_positive,
                               horizon_comparison=dict(
                                   witness=self._horizon_comparison(paired, draft, dict(zip(
                                       witness['cases'], witness['references'], strict=True))),
                                   positive=self._horizon_comparison(traced_positive, draft, dict.fromkeys(positive, parent))),
                               interpretation='First-feasible (0s proxy) and later ranks can reverse. '
                               'An early lead alone is insufficient. Compare throughput and independently '
                               'budgeted search trajectories when combining complementary mechanisms.',
                               min_witness_pairs=req_neg,
                               min_non_witness_pairs=max(4, self.profile['min_pairs'] - req_neg))
            states['synthesis'], synthesis = self._stage('synthesis', input_synth, draft=draft, witness=witness, **common)
            repairs = [r['candidate'] for r in synthesis.journal.of('formal_result')]
            candidates.extend(repairs)
            repair = states['synthesis'].get('delivery') or {}
            if repairs:
                tests['synthesis'] = repair.get('formal', repairs[-1]['formal'])
            if repair.get('status') == 'accepted_board':
                champion, reason = repair['source_id'], 'synthesis passed original board and counterexample'
                admissions.append(champion)
            else:
                reason = 'confirmed regressions left unresolved by synthesis'

        new_elites = [sid for sid in dict.fromkeys(admissions) if sid not in elites]
        evolved = [*evolved, *new_elites]
        counts = dict(prior['stagnation_count'])
        counts[parent] = 0 if new_elites else counts.get(parent, 0) + 1
        updated, locked, added = self._refresh(board, protected, champion, evolved, witness, reason,
                                              previous, candidates, states)
        selection = self.select_archive(updated, evolved, counts) if evolved else None
        if selection:
            champion = selection['champion']
        proposed_id = proposal['source_id'] if proposal else None
        outcomes = [dict(source_id=c['source_id'], hypothesis=c['hypothesis'],
                         reason=(reason if c['source_id'] in (champion, proposed_id)
                                 else c['formal'].get('reason', 'rejected by formal gates')),
                         promoted=c['source_id'] == champion, formal_accepted=c['formal']['accepted'],
                                 archived=c['source_id'] in evolved,
                         failed_checks=c['formal']['failed_checks'])
                    for c in candidates]
        return dict(round=self.round, champion=champion, board=updated, protected=sorted(locked),
                    parent=parent, candidates=list(dict.fromkeys(c['source_id'] for c in candidates)),
                    candidate_outcomes=outcomes, stages=states, tests=tests, reason=reason,
                    counterexample=witness, witnesses_added=sorted(locked - protected),
                    challenges_added=added, evicted=sorted(set(board) - set(updated)),
                    selection=selection, elite_admissions=new_elites)

    def select_archive(self, board, evolved, counts):
        self.ledger.evaluate([self.seed, *evolved], board)
        return select_elites({sid: self.ledger.objectives(sid, board) for sid in evolved},
                             self.ledger.objectives(self.seed, board), counts)

    def _falsify(self, proposal, context, common, states):
        draft, parent = proposal['source_id'], common['parent']
        references = [parent]
        payload = dict(incumbent_source=context['incumbent_source'], draft_source=self.archive.read_source(draft),
                       draft_source_id=draft, diff=proposal['diff'], history=context['history'],
                       historical_pool=references, batch_size=self.profile['anti_count'],
                       min_losses=self.profile['anti_losses'])
        states['antithesis'], tools = self._stage('antithesis', payload, draft=draft,
                                                  **dict(common, elites=references))
        batches = tools.journal.of('counterexample')
        valid = [b for b in batches if b.get('valid') is True and not b.get('host_fallback')]
        if not valid:
            if any(b.get('draft_failures') for b in batches if not b.get('host_fallback')):
                return parent, 'draft failed on a legal falsification instance', None
            low, high = self.profile['city_range']
            count = self.profile['anti_count']
            sizes = [round(low + (high - low) * i / max(1, count - 1)) for i in range(count)]
            generated = tools.generate_cases(UNIFORM_FALLBACK, {}, sizes, 'controller uniform fallback')
            fallback = tools.measure_counterexamples([c['id'] for c in generated['cases']], host_fallback=True)
            states['antithesis'] = dict(states['antithesis'], host_fallback=fallback)
            if fallback.get('valid') is True and not fallback['confirmed']:
                return draft, 'uniform fallback completed without confirmed counterexample', None
            return parent, 'uniform fallback invalid or confirmed counterexample', None
        confirmed = [b for b in valid if b['confirmed']]
        if confirmed:
            witness = max(confirmed, key=lambda b: (b['mean_pct'], b['losses']))
            return parent, 'external counterexample confirmed', dict(witness, origin='external')
        return draft, 'no confirmed counterexample in valid batches', None

    def _in_board_witness(self, board, parent, pairs):
        losses = sorted(((pct, cid) for pct, cid in zip(pairs['per_case_pct'], board, strict=True)
                         if pct > 0), reverse=True)[:self.profile['anti_count']]
        cases = [cid for _, cid in losses]
        old = self.ledger.objectives(parent, cases)
        indices = {cid: index for index, cid in enumerate(board)}
        return dict(origin='in_board', cases=cases, references=[parent] * len(cases),
                    reference_objectives=old, delta=[pairs['delta'][indices[cid]] for cid in cases],
                    per_case_pct=[pct for pct, _ in losses], losses=len(cases),
                    mean_pct=sum(pct for pct, _ in losses) / len(cases))

    def _refresh(self, board, protected, champion, evolved, witness, reason, previous, candidates, states):
        repair = states.get('synthesis', {}).get('delivery') or {}
        repaired = repair.get('status') == 'accepted_board' and repair['source_id'] == champion
        external, internal, rejected_external = [], [], []
        if witness and witness['origin'] == 'external':
            if repaired:
                ranked = sorted(zip(witness['per_case_pct'], witness['cases'], strict=True), reverse=True)
                external = [cid for _, cid in ranked[:self.profile['witnesses']]]
            rejected_external = [cid for cid in witness['cases'] if cid not in external]
        elif witness and repaired:
            internal = witness['cases'][:4]
        payload = dict(champion_source=self.archive.read_source(champion), round_outcome=reason,
                       counterexample=witness, observations=self._feedback(board, champion, protected),
                       frontier_min=self.profile['frontier_min'], frontier_max=self.profile['frontier_max'])
        visible_sources = [*previous, *(c['source_id'] for c in candidates)]
        states['frontier'], tools = self._stage('frontier', payload, board=board, parent=champion,
                                               elites=evolved, protected=protected,
                                               previous=visible_sources, witness=witness)
        proposed = tools.frontier_cases(exclude=[*external, *rejected_external])
        ranked = [*external, *rejected_external, *proposed]
        measured_sources = list(dict.fromkeys([self.seed, champion, *evolved]))
        self.ledger.evaluate(measured_sources, ranked)
        legal = {cid for cid in ranked if objective(self.ledger.get(self.seed, cid)) is not None
                 and self.ledger.get(champion, cid)['self_regret'] is not None
                 and all(objective(self.ledger.get(sid, cid)) is not None for sid in evolved)}
        external = [cid for cid in external if cid in legal]
        challengers = [cid for cid in proposed if cid in legal][:self.profile['frontier_max']]
        challengers += [cid for cid in rejected_external if cid in legal]
        pool = list(dict.fromkeys([*board, *external, *challengers]))
        self.ledger.evaluate(evolved, pool)
        self.ledger.measure_relabels(champion, pool)
        scores = {cid: self._retention(cid, evolved, champion) for cid in pool}
        updated, locked = frontier_board(board, protected, external, challengers, scores,
                                         self.profile['protection_cap'], in_board_witnesses=internal)
        return updated, locked, sorted(set(updated) - set(board))

    def _retention(self, cid, elites, champion):
        evolved = [sid for sid in elites if sid != self.seed]
        values = [objective(self.ledger.get(s, cid)) for s in evolved]
        valid = [v for v in values if v is not None]
        spread = 100 * (max(valid) - min(valid)) / min(valid) if len(valid) >= 2 else 0.0
        hardness = self.ledger.difficulty(champion, cid)['hardness']
        return hardness if hardness is not None else 0.0, spread

    def _witness_traces(self, witness, draft, parent):
        return {cid: {sid: convergence(self.ledger.get(sid, cid)) for sid in dict.fromkeys([draft, parent, ref])}
                for cid, ref in zip(witness['cases'], witness['references'], strict=True)}

    def _horizon_comparison(self, traces, source, references):
        limit = self.profile['seconds']
        def at(record, time_s):
            progress = (record or {}).get('progress') or {}
            if time_s == 0:
                return (progress.get('first_feasible') or {}).get('objective')
            if time_s == limit:
                return objective(record)
            return next((c['objective'] for c in progress.get('checkpoints', [])
                         if c['at_s'] == time_s), None)

        output = []
        for time_s in (0, 0.2 * limit, 0.5 * limit, 0.75 * limit, limit):
            pairs = [(at(rows[source], time_s), at(rows[references[cid]], time_s))
                     for cid, rows in traces.items()]
            legal = [(x, y) for x, y in pairs if x is not None and y is not None]
            scores = compare(*zip(*legal)) if legal else {}
            output.append(dict(at_s=time_s, pairs=len(legal), **{k: scores.get(k) for k in
                               ('wins', 'losses', 'ties', 'mean_pct')}))
        return output

