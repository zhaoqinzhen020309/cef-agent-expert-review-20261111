
import numpy as np
import pytest

from cef.baselines_ext.contract import check_source, objective
from cef.baselines_ext.evaluator import Evaluator, frozen_board, tsplib60
from cef.baselines_ext.llm_metering import LlmLedger, MeteredLoopbackProxy, MODEL, request_options
from cef.baselines_ext.persistence import Jsonl


SOLVER = """\
from decimal import Decimal
from array import array
import numpy as np

def solve(instance, time_limit_s, seed, observer=None):
    try:
        raise StopIteration
    except StopIteration:
        marker = bytearray(array('B', [1]))
    assert Decimal('1') == marker[0]
    tour = np.arange(len(instance['distance_matrix']), dtype=np.int64)
    np.random.default_rng(seed).shuffle(tour)
    assert np.linalg.norm(instance['distance_matrix'][0]) > 0
    if observer:
        observer(tour)
    return tour
"""


def test_model_configuration():
    assert MODEL == 'deepseek-flash'
    assert request_options() == dict(model=MODEL, extra_body={'thinking': {'type': 'enabled'}},
                                     reasoning_effort='high', max_tokens=65536, stream=True,
                                     stream_options={'include_usage': True}, timeout=1800.0)


@pytest.mark.parametrize('name', ['scipy', 'networkx', 'os', 'socket'])
def test_restricted_imports(name):
    with pytest.raises(ValueError, match='import denied'):
        check_source(f'import {name}\n' + SOLVER)


def test_numpy_contract():
    matrix = np.ones((3, 3))
    assert objective(matrix, np.arange(3)) == 3
    assert objective(matrix, [np.int64(x) for x in range(3)]) == 3
    for invalid in (np.arange(3).reshape(1, -1), [False, 1, 2], [np.bool_(False), 1, 2]):
        with pytest.raises(ValueError):
            objective(matrix, invalid)


def test_real_boards():
    board = frozen_board(2025)
    assert board.origin == 's2025_20261127_173405_588226'
    assert len(board.cases) == 64
    first = np.asarray(board.instance(next(iter(board.cases)))['distance_matrix'])
    assert np.any(first != np.floor(first))
    external = tsplib60()
    assert len(external) == 60
    assert external['eil51']['reference'] == 426
    assert np.issubdtype(external['eil51']['matrix'].dtype, np.integer)


def test_torn_jsonl(tmp_path):
    path = tmp_path / 'ledger.jsonl'
    log = Jsonl(path)
    log.append({'a': 1})
    with path.open('ab') as stream:
        stream.write(b'{"a":')
    assert Jsonl(path).read() == [{'a': 1}]
    Jsonl(path).append({'a': 2})
    assert path.read_text().splitlines() == ['{"a":1}', '{"a":2}']


def test_worker_observer_and_resume(tmp_path):
    board = frozen_board(2025)
    cid = next(iter(board.cases))
    parameters = dict(seed=2025, workers=1, dev_limit=2, ext_limit=2)
    with Evaluator(tmp_path, board, **parameters) as evaluator:
        first = evaluator.evaluate(SOLVER, [cid])[0]
        assert first['objective'] > 0
        assert first['stationary_score'] == 1
        path = evaluator.cache.path
    with path.open('ab') as stream:
        stream.write(b'{"source_id":')
    with Evaluator(tmp_path, board, **parameters) as evaluator:
        assert evaluator.evaluate(SOLVER, [cid])[0] == first
    assert len(Jsonl(path).read()) == 1


def test_stream_retry_loopback_and_usage(tmp_path):
    from contextlib import nullcontext
    from types import SimpleNamespace

    import httpx

    class Provider:
        def __init__(self):
            self.requests = []
            self.chat = SimpleNamespace(completions=self)

        def create(self, **request):
            self.requests.append(request)
            is_first = len(self.requests) == 1
            content = 'partial' if is_first else '<CODE>\n' + SOLVER + '</CODE>'
            delta = SimpleNamespace(content=content, reasoning_content='analysis')
            choice = SimpleNamespace(delta=delta, finish_reason='length' if is_first else 'stop')
            usage = SimpleNamespace(model_dump=lambda: dict(prompt_tokens=15, completion_tokens=10,
                                     prompt_cache_hit_tokens=3,
                                     completion_tokens_details=dict(reasoning_tokens=4)))
            return nullcontext(iter([SimpleNamespace(choices=[choice], usage=usage, id='test')]))

    provider = Provider()
    ledger = LlmLedger(tmp_path, client=provider)
    with MeteredLoopbackProxy(ledger) as server, httpx.Client(trust_env=False) as client:
        response = client.post(server.endpoint + '/chat/completions', json={
            'model': MODEL, 'temperature': 0.0, 'messages': [
                {'role': 'user', 'content': 'first'}, {'role': 'user', 'content': 'second'}]})
    assert response.status_code == 200
    reply = response.json()['choices'][0]['message']
    assert reply['content'].startswith('<CODE>\n' + chr(96) * 3 + 'python')
    assert reply['reasoning_content'] == 'analysis'
    assert len(provider.requests) == 2
    assert provider.requests[0]['messages'][0]['content'] == 'first\n\nsecond'
    assert len(provider.requests[1]['messages']) == 1
    assert all('temperature' not in request and request['stream'] for request in provider.requests)
    settled = [row for row in ledger.log.read() if row['event'] == 'completed']
    assert [row['finish_reason'] for row in settled] == ['length', 'stop']
    assert all(row['usage']['reasoning_tokens'] == 4 and row['usage']['cache_hit_tokens'] == 3 for row in settled)
