"""Offline and real native-tool smoke with controlled selection measurements."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from cef.fce import DEFAULT_PROFILE, FCE, model_config
from cef.fce_measurements import TrainingLedger
from cef.ledger import BudgetLedger
from cef.model import Model
from cef.store import Archive, canonical
from runCEFFCE_TSP import SEED_PATH, benchmark, test_binding as external_binding


PROFILE = dict(DEFAULT_PROFILE, capacity=10, rounds=1, seconds=3.0, workers=4,
               frontier_min=2, frontier_max=3, turns=dict(
                   cold=4, thesis=6, antithesis=5, synthesis=6, frontier=5))
GENERATOR = """import random
def generate(n_cities, seed, parameters):
    rng = random.Random(seed)
    return [(rng.random(), rng.random()) for _ in range(n_cities)]
"""


class ControlledLedger(TrainingLedger):
    """Keep real executions, overlay deterministic outcomes only for the smoke gates."""

    def __init__(self, root, profile, materials, sources, seed):
        super().__init__(root, profile, materials, sources)
        self.seed = seed
        self.board = []
        self.candidates = []

    def evaluate(self, sources, cases):
        result = super().evaluate(sources, cases)
        for source in sources:
            for cid, observed in zip(cases, result[source], strict=True):
                self.records[source, cid] = self.control(source, cid, observed)
        return {source: [self.records[source, cid] for cid in cases] for source in sources}

    def paired_probe(self, source, references, journal, probe_key):
        measured = super().paired_probe(source, references, journal, probe_key)
        return {cid: [self.control(source, cid, records[0]), self.control(references[cid], cid, records[1])]
                for cid, records in measured.items()}

    def control(self, source, cid, observed):
        if source == self.seed:
            return observed
        if source not in self.candidates:
            self.candidates.append(source)
        assert observed['valid'], observed
        if cid not in self.board:
            return observed
        factors = [.90, .90, .90, 1.001, 1.001, 1., 1., 1., 1.001, 1.001]
        factor = factors[self.board.index(cid)] if source == self.candidates[0] else .95
        return dict(observed, self_regret=0.01, objective=self.records[self.seed, cid]['objective'] * factor)


class SmokeModel(Model):
    async def _receive_native(self, request, timeout, state):
        name = request['tools'][0]['function']['name']
        await super()._receive_native(dict(request, tool_choice=dict(
            type='function', function=dict(name=name))), timeout, state)


class FixtureAgent:
    def __init__(self, role, seed, provider=None, deadline=None):
        self.role, self.seed, self.provider, self.deadline = role, seed, provider, deadline
        self.archive = provider.archive if provider else None
        self.config = provider.config if provider else {}

    def exchange(self, messages, tools, role):
        state = json.loads(messages[1]['content'])['state']
        replies = [json.loads(r['content']) for r in messages if r['role'] == 'tool']
        name, args = self.next_call(state, replies)
        if self.provider:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('five-minute smoke deadline reached')
            self.provider.config['request_timeout_s'] = min(55 if args is None else 25, remaining)
            if args is None:
                direction = (
                    'Use register_solver now. Independently produce a short, complete candidate module from the '
                    'provided frozen seed and current contract. Keep the module under 55 lines. Keep the observer signature and report the first '
                    'feasible solution; do not catch computation exceptions. No other tool call in this response.'
                )
            else:
                direction = ('Wiring smoke fixture. Call the native tool exactly once, with these complete JSON arguments verbatim: '
                             + canonical(dict(name=name, arguments=args)))
            selected = [tool for tool in tools if tool['function']['name'] == name]
            reply = self.provider.exchange([*messages, dict(role='user', content=direction)], selected, role)
            calls = reply['message'].get('tool_calls', [])
            assert len(calls) == 1 and calls[0]['function']['name'] == name, (name, [c['function']['name'] for c in calls])
            actual = json.loads(calls[0]['function']['arguments'])
            if args is None:
                assert isinstance(actual.get('source'), str) and actual['source']
            else:
                assert actual == args, (actual, args)
            return reply
        if args is None:
            args = dict(source=self.seed + '\n# Offline identity: ' + role + '\n')
        call = dict(id=f'call_{len(replies)}', type='function',
                    function=dict(name=name, arguments=canonical(args)))
        return dict(finish_reason='tool_calls', message=dict(role='assistant', content=None, tool_calls=[call]))

    def next_call(self, state, replies):
        index = len(replies)
        if self.role in ('thesis', 'synthesis'):
            if index == 0:
                return 'register_solver', None
            sid = replies[0]['source_id']
            if index == 1:
                ids = [r['id'] for r in state['observations']]
                return 'compare_sources', dict(source_id=sid, cases=ids[:8] if self.role == 'thesis' else ids)
            if index == 2:
                return 'whole_solver_decision', dict(source_id=sid, evidence=[replies[1]['id']],
                                                     hypothesis='Exercise submitted-source recovery under controlled observations.')
            assert self.role == 'thesis' and index == 3, (self.role, replies[-1])
            assert replies[-1]['formal_attempts_remaining'] == 1 and 'task_completion' not in replies[-1]
            assert len(replies[-1]['worst_losses']) == 4
            return 'report_blocker', dict(reason='Smoke fixture stops after confirming first formal feedback.')
        if index == 0:
            sizes = list(range(100, 110)) if self.role == 'cold' else [110, 111, 112]
            return 'generate_cases', dict(source=GENERATOR, parameters={}, label=self.role, sizes=sizes)
        ids = [r['id'] for r in replies[0]['cases']]
        if self.role == 'cold':
            return 'submit_candidate', dict(cases=ids)
        if index == 1:
            return 'measure_frontier', dict(cases=ids)
        return 'submit_candidate', dict(reason='Controlled smoke measurements complete.')


def micro_smoke(root, *, live):
    seed = SEED_PATH.read_text(encoding='utf-8')
    start = time.monotonic()

    def factory(role, archive):
        config = model_config(role, smoke=True)
        config['model_sampling'] = {'thinking': {'type': 'disabled'}}
        provider = SmokeModel(config, archive, BudgetLedger(archive, {}, enforce_limits=False)) if live else None
        return FixtureAgent(role, seed, provider, start + 275)

    engine = FCE(root, PROFILE, seed, model_factory=factory)
    engine.ledger = ControlledLedger(root, PROFILE, engine.materials, engine.archive, engine.seed)
    cold = engine.step(0)
    engine.ledger.board = cold['board']
    improved = engine.step(1)
    assert not improved['tests']['thesis']['accepted'], improved
    assert improved['tests']['thesis']['complete_board']
    assert 'blocker' in improved['stages']['thesis']
    assert 'antithesis' not in improved['stages']
    assert improved['counterexample']['origin'] == 'in_board'
    repair = improved['tests']['synthesis']
    assert repair['accepted'] and repair['combined'] == repair['board']
    assert improved['champion'] == improved['candidates'][-1]
    assert len(improved['board']) == len(set(improved['board'])) == PROFILE['capacity']
    assert set(improved['protected']) == set(improved['counterexample']['cases'])
    assert set(improved['protected']) <= set(cold['board'])
    resumed = FCE(root, PROFILE, seed, model_factory=factory)
    assert resumed.step(1) == improved
    ids = ('eil51', 'berlin52')
    assert benchmark(resumed, external_binding(PROFILE, ids), subset=ids, eval_scope='all')
    size = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    requests = sum(len(Archive(p.parent, read_only=True).of('provider_request'))
                   for p in root.glob('rounds/*/*/provider/facts.jsonl'))
    print(f'Smoke complete | controlled gates | sources=3 | external=6/6 | provider={requests} '
          f'| elapsed={time.monotonic()-start:.1f}s | bytes={size}', flush=True)


def test_fce_all_stages_and_resume(tmp_path):
    micro_smoke(tmp_path, live=False)


if __name__ == '__main__':
    from cef.cli import load_env
    from runCEFFCE_TSP import ROOT
    load_env(ROOT / '.env')
    with TemporaryDirectory(prefix='cef_fce_smoke_') as temporary:
        micro_smoke(Path(temporary), live=True)
