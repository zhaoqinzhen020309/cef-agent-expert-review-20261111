"""Native tools for the independent FCE research stages."""
import difflib

from .fce_measurements import convergence, objective
from .fce_rules import antithesis, clean_solver, compare
from .store import canonical, digest
from .task_tools import _schema


FORMAL_LIMIT = 2
STR = {'type': 'string'}
OBJ = {'type': 'object'}
IDS = {'type': 'array', 'items': STR, 'uniqueItems': True}
COUNTS = {'type': 'array', 'items': {'type': 'integer'}}


def schemas(role):
    specs = {
        'generate_cases': ('Generate distinct points using your Python generator. Use affine normalization (x - min) / span; do not clip points to boundary corners in duplicate-retry loops.', dict(
            source=STR, parameters=OBJ, sizes=COUNTS, label=STR)),
        'audit_cold_batch': ('Check chosen generated cases for size span and seed sensitivity to deterministic relabeling.',
                             dict(cases=IDS)),
        'checkpoint_context': ('Save evidence IDs and a brief research summary; start a fresh context.',
                               dict(summary=STR)),
        'compare_sources': ('Run same-case paired 60-second tests against the stage reference.', dict(
            source_id=STR, cases=IDS)),
        'register_solver': ('Register a full solve module for testing; returns its immutable source ID.', dict(source=STR)),
        'measure_counterexamples': ('Test one same-distribution batch against the direct parent of this draft.', dict(
            cases=IDS)),
        'measure_frontier': ('Measure full-budget champion, early-to-final regret, and same-budget relabeling when needed.', dict(cases=IDS)),
        'read_source': ('Read a solver or generator source belonging to this experiment.', dict(source_id=STR)),
        'inspect_case': ('Read generator provenance and available stage-specific measured convergence.', dict(case_id=STR)),
        'whole_solver_decision': ('Submit a tested solver and copy the exact receipt id field returned by compare_sources for this source. Do not supply case IDs. The first unsuccessful full-board attempt returns feedback for one revision.', dict(
            source_id=STR, evidence=IDS, hypothesis=STR)),
        'report_blocker': ('Close this stage with a specific blocker and its evidence.', dict(reason=STR)),
        'submit_candidate': ('Submit the chosen 64 distinct cold-start cases.' if role == 'cold'
                             else 'Conclude this research stage with a short evidence-grounded explanation.',
                             dict(cases=IDS) if role == 'cold' else dict(reason=STR)),
    }
    stage = {
        'cold': ('generate_cases', 'audit_cold_batch', 'submit_candidate'),
        'thesis': ('register_solver', 'compare_sources', 'whole_solver_decision'),
        'antithesis': ('generate_cases', 'measure_counterexamples', 'submit_candidate'),
        'synthesis': ('register_solver', 'compare_sources', 'whole_solver_decision'),
        'frontier': ('generate_cases', 'measure_frontier', 'submit_candidate'),
    }
    return [_schema(name, specs[name][0], specs[name][1], list(specs[name][1]))
            for name in (*stage[role], 'read_source', 'inspect_case', 'checkpoint_context', 'report_blocker')]


def unified_diff(old, new):
    return ''.join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                       fromfile='parent.py', tofile='candidate.py'))


class ResearchTools:
    def __init__(self, engine, role, journal, *, board, parent, elites, draft=None, witness=None, previous=(), protected=()):
        self.engine = engine
        self.role = role
        self.journal = journal
        self.materials = engine.materials
        self.ledger = engine.ledger
        self.archive = engine.archive
        self.parent = parent
        self.board = board
        self.elites = elites
        self.draft = draft
        self.witness = witness or {}
        self.previous = set(previous)
        self.protected = set(protected)
        self.formal_attempts = len(journal.of('formal_started'))
        self.best_split_draft = None
        for record in journal.of('formal_result'):
            self._consider_split(record['candidate'])
        self.registered = set(journal.of('registered_solver'))
        self.generated = {cid for batch in journal.of('generated') for cid in batch}
        self.references = dict.fromkeys(board, parent)
        self.references.update(zip(self.witness.get('cases', []), self.witness.get('references', [])))
        self.protected_geometry = {self.materials.cases[c]['geometry'] for c in board}

    def call(self, name, args, *, call_id=None):
        if name == 'measure_counterexamples' and 'host_fallback' in args:
            raise ValueError('host_fallback is reserved for the controller')
        try:
            if name == 'compare_sources' and call_id is not None:
                return self.compare_sources(**args, call_id=call_id)
            return getattr(self, name)(**args)
        except SyntaxError as exc:
            raise ValueError(f'Python source syntax error: {exc}') from exc

    def generate_cases(self, source, parameters, sizes, label):
        if not isinstance(sizes, list) or not 1 <= len(sizes) <= self.engine.profile['capacity']:
            raise ValueError('batch must fit the board capacity')
        if self.role == 'frontier' and len(sizes) > self.engine.profile['frontier_max']:
            raise ValueError('frontier batches may contain at most the configured frontier maximum')
        count = self.engine.profile['anti_count']
        if self.role == 'antithesis' and len(sizes) != count:
            raise ValueError(f'counterexample generator must produce exactly {count} cases in one distribution')
        cases = self.materials.generate(self.journal.root.parent.name + '/' + str(self.engine.round),
                                        source, parameters, sizes, label)
        if (len(cases) != len(self.materials.distinct(cases)) or
                any(self.materials.cases[c]['geometry'] in self.protected_geometry for c in cases)):
            raise ValueError('generator returned repeated geometry or an existing board instance')
        if cases not in self.journal.of('generated'):
            self.journal.add('generated', cases)
        self.generated.update(cases)
        return dict(cases=self.materials.describe(cases))

    def audit_cold_batch(self, cases):
        cases = self._cases(cases, self.generated)
        seed = self.engine.seed
        relabels = [self.materials.relabel(c) for c in cases]
        self.ledger.evaluate([seed], cases + relabels)
        originals = self.ledger.objectives(seed, cases)
        relabelled = self.ledger.objectives(seed, relabels)
        sizes = sorted({self.materials.cases[c]['n'] for c in cases})
        return dict(sizes=sizes, initial=originals, relabelled=relabelled,
                    changed=sum(compare([a], [b])['ties'] == 0 for a, b in zip(originals, relabelled)
                                if a is not None and b is not None))

    def checkpoint_context(self, summary):
        if not isinstance(summary, str) or not 1 <= len(summary.strip()) <= 4000:
            raise ValueError('provide a compact summary with evidence and source IDs')
        return dict(context_checkpoint=dict(summary=summary, registered=sorted(self.registered),
                                            generated=sorted(self.generated),
                                            formal_attempts=self.formal_attempts))

    def _cases(self, cases, allowed, limit=None):
        if not isinstance(cases, list) or not cases or any(not isinstance(c, str) for c in cases):
            raise ValueError('provide a nonempty list of case IDs')
        if len(set(cases)) != len(cases) or not set(cases) <= set(allowed):
            raise ValueError('case IDs must be distinct and from this stage')
        if limit is not None and len(cases) > limit:
            raise ValueError(f'case count may not exceed {limit}')
        return cases

    def register_solver(self, source):
        if not isinstance(source, str) or not source or len(source) > 150000:
            raise ValueError('provide complete Python source')
        clean_solver(source)
        sid = self.archive.source(source)
        if sid == self.parent:
            raise ValueError('solver source equals its parent')
        if sid not in self.registered:
            self.journal.add('registered_solver', sid)
            self.registered.add(sid)
        return dict(source_id=sid)

    def compare_sources(self, source_id, cases, *, call_id=None):
        cases = self._cases(cases, self.references)
        if source_id not in self.registered:
            raise ValueError('register the complete solver before comparing it')
        references = {cid: self.references[cid] for cid in cases}
        key = digest(canonical(dict(source=source_id, references=references, cases=cases, call_id=call_id)))
        measured = self.ledger.paired_probe(source_id, references, self.journal, key)
        rows = []
        for cid in cases:
            old = self.references[cid]
            new_result, old_result = measured[cid]
            value, baseline = objective(new_result), objective(old_result)
            rows.append(dict(case=cid, reference=old, new=value, old=baseline,
                             self_regret=new_result['self_regret'],
                             delta=compare([value], [baseline])['mean_delta']
                             if None not in (value, baseline) else None))
        legal = [r for r in rows if r['delta'] is not None and r['self_regret'] is not None]
        stats = compare([r['new'] for r in legal], [r['old'] for r in legal]) if legal else None
        evidence = digest(canonical([key, rows]))
        receipt = dict(id=evidence, source_id=source_id, pairs=rows, valid_pairs=len(legal), stats=stats)
        missing = [r['case'] for r in rows if r['new'] is not None and r['self_regret'] is None]
        if missing:
            receipt.update(missing_early_observation=missing,
                           guidance='Call observer immediately on constructing the first feasible solution.')
        if not any(r['id'] == evidence for r in self.journal.of('solver_probe')):
            self.journal.add('solver_probe', receipt)
        return receipt

    def whole_solver_decision(self, source_id, evidence, hypothesis):
        if source_id not in self.registered or not isinstance(hypothesis, str) or not hypothesis.strip():
            raise ValueError('registered source and a concise hypothesis required')
        receipts = {r['id']: r for r in self.journal.of('solver_probe') if r['source_id'] == source_id}
        if (not isinstance(evidence, list) or not evidence
                or any(not isinstance(item, str) or item not in receipts for item in evidence)
                or len(set(evidence)) != len(evidence)):
            raise ValueError('Use the unique probe receipt id(s) returned by compare_sources, not case IDs. '
                             f'Available receipt IDs for this source: {sorted(receipts)}')
        if self.role == 'thesis':
            min_pairs = self.engine.profile['min_pairs']
            qualifying = [receipts[e] for e in evidence if receipts[e]['valid_pairs'] >= min_pairs
                          and receipts[e]['stats']['mean_delta'] < 0
                          and receipts[e]['stats']['wins'] > receipts[e]['stats']['losses']]
            if not qualifying:
                raise ValueError(f'need at least one paired probe with {min_pairs} valid cases, mean delta < 0, and wins > losses')
        else:
            valid = {r['case'] for e in evidence for r in receipts[e]['pairs']
                     if r['delta'] is not None and r['self_regret'] is not None}
            negative = set(self.witness['cases'])
            req_neg = min(4, len(negative))
            req_pos = max(4, self.engine.profile['min_pairs'] - req_neg)
            if len(valid & negative) < req_neg or len(valid & (set(self.board) - negative)) < req_pos:
                raise ValueError(f'synthesis needs {req_neg} distinct witness pairs and '
                                 f'{req_pos} distinct non-witness board pairs')
        clean_solver(self.archive.read_source(source_id))
        started = self.journal.of('formal_started')
        finished = self.journal.of('formal_result')
        prior = next((r for r in finished if r['candidate']['source_id'] == source_id), None)
        if prior:
            return prior['tool_result']
        reservation = next((r for r in started if r['source_id'] == source_id), None)
        if reservation is None:
            if self.formal_attempts >= FORMAL_LIMIT:
                raise ValueError('formal attempt budget exhausted')
            reservation = dict(source_id=source_id, evidence=evidence, hypothesis=hypothesis,
                               attempt=self.formal_attempts + 1)
            self.journal.add('formal_started', reservation)
            self.formal_attempts += 1

        witness = self.witness if self.role == 'synthesis' else None
        formal = self.engine._formal(source_id, self.board, self.parent, self.protected, witness)
        candidate = dict(source_id=source_id, evidence=reservation['evidence'],
                         hypothesis=reservation['hypothesis'], formal=formal,
                         diff=unified_diff(self.archive.read_source(self.parent), self.archive.read_source(source_id)))
        self._consider_split(candidate)
        remaining = FORMAL_LIMIT - self.formal_attempts
        result = dict(formal=formal, formal_attempts_remaining=remaining)
        if formal['accepted']:
            result['task_completion'] = dict(accepted=True, value=dict(candidate, status='accepted_board'))
        else:
            if 'board' in formal:
                losses = [(pct, cid) for pct, cid in zip(formal['board']['per_case_pct'], self.board, strict=True)
                          if pct > 0]
                result['worst_losses'] = [dict(self.materials.describe([cid])[0], regression_pct=pct)
                                          for pct, cid in sorted(losses, reverse=True)[:8]]
            if remaining:
                result['guidance'] = 'Use the formal results to revise and probe a new source before the last attempt.'
            else:
                value = (dict(self.best_split_draft, status='split_draft') if self.best_split_draft
                         else dict(candidate, status='rejected'))
                result['task_completion'] = dict(accepted=True, value=value)
        self.journal.add('formal_result', dict(candidate=candidate, tool_result=result))
        return result

    def _consider_split(self, candidate):
        formal = candidate['formal']
        if (self.role == 'thesis' and formal.get('complete_board') and not formal['accepted']
                and formal['board']['losses'] >= 1
                and formal['candidate_score_pct'] < formal['parent_score_pct'] - 1e-12
                and (self.best_split_draft is None
                     or formal['candidate_score_pct'] < self.best_split_draft['formal']['candidate_score_pct'])):
            self.best_split_draft = candidate

    def measure_counterexamples(self, cases, *, host_fallback=False):
        cases = self._cases(cases, self.generated, self.engine.profile['anti_count'])
        if (not host_fallback and cases not in self.journal.of('generated')) or len(cases) != self.engine.profile['anti_count']:
            raise ValueError('one exact generated same-distribution batch is required')
        self.ledger.evaluate([self.draft, *self.elites], cases)
        result = antithesis(self.ledger.objectives(self.draft, cases),
                            {sid: self.ledger.objectives(sid, cases) for sid in self.elites},
                            self.engine.profile['anti_count'], self.engine.profile['anti_losses'])
        result.update(cases=cases, host_fallback=host_fallback,
                      draft_failures=[dict(case=cid, error=self.ledger.get(self.draft, cid).get('error'))
                                      for cid in cases if objective(self.ledger.get(self.draft, cid)) is None])
        if result not in self.journal.of('counterexample'):
            self.journal.add('counterexample', result)
        return result

    def measure_frontier(self, cases):
        cases = self._cases(cases, self.generated, self.engine.profile['frontier_max'])
        self.ledger.evaluate([self.parent], cases)
        self.ledger.measure_relabels(self.parent, cases)
        rows = [dict(case=cid, **convergence(self.ledger.get(self.parent, cid)),
                     **self.ledger.difficulty(self.parent, cid)) for cid in cases]
        seen = {r['case'] for r in self.journal.of('frontier')}
        for row in rows:
            if row['case'] not in seen:
                self.journal.add('frontier', row)
        return dict(rows=[{k: v for k, v in row.items() if k != 'progress'} for row in rows])

    def read_source(self, source_id):
        allowed = {self.parent, self.draft, *self.elites, *self.registered, *self.previous}
        allowed |= {self.materials.cases[c]['generator'] for c in self.generated | set(self.references)}
        if source_id not in allowed:
            raise ValueError('source does not belong to this research stage')
        return dict(source_id=source_id, source=self.archive.read_source(source_id))

    def inspect_case(self, case_id):
        self._cases([case_id], self.generated | set(self.references))
        sources = [self.parent] if self.role in ('thesis', 'frontier', 'cold') else [self.parent, self.draft, *self.elites]
        return dict(case=self.materials.cases[case_id], results={
            sid: convergence(self.ledger.get(sid, case_id)) for sid in dict.fromkeys(sources) if sid})

    def submit_candidate(self, *, cases=None, reason=None):
        if self.role == 'cold':
            cases = self._cases(cases, self.generated, self.engine.profile['capacity'])
            if len(self.materials.distinct(cases)) != self.engine.profile['capacity']:
                raise ValueError('cold start needs a full board of distinct generated cases')
            value = dict(cases=cases)
        else:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError('submit a short evidence-grounded reason')
            if self.role == 'antithesis':
                valid = [b for b in self.journal.of('counterexample') if b.get('valid') is True]
                if not valid:
                    raise ValueError('need a valid paired batch before concluding falsification; fix the failed batch and retest')
            if self.role == 'frontier' and len(self.frontier_cases()) < self.engine.profile['frontier_min']:
                raise ValueError('measure enough valid new cases with observed convergence first')
            value = dict(reason=reason)
            if self.role == 'antithesis':
                value['confirmed_count'] = sum(b['confirmed'] for b in valid)
        result = dict(accepted=True, value=value)
        if self.role == 'antithesis':
            result['confirmed_count'] = value['confirmed_count']
        return result

    def frontier_cases(self, *, exclude=()):
        eligible = [r for r in self.journal.of('frontier') if r['hardness'] is not None]
        ranked = sorted(eligible, key=lambda r: (-r['hardness'], r['case']))
        return self.materials.distinct([r['case'] for r in ranked], against=[*self.board, *exclude])

    def report_blocker(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError('blocker must describe an actual problem')
        return dict(blocked=True, reason=reason)

