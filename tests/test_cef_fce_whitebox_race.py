import math
from types import SimpleNamespace

import pytest

from cef.fce_whitebox_profile import measure_diagnostic
from cef.fce_whitebox_race import RaceBoard, choose_delivery
from cef.fce_whitebox_sandbox import check_script, run_script
from cef.fce_whitebox_tools import WhiteboxTools, compose_solver, screening_feedback
from cef.stable_selection import ObjectiveAdapter
from cef.store import Archive
from cef.tasks import TaskAdapter


def board():
    sizes = dict(zip(map(str, range(64)), [100, 208, 361, 600] * 16))
    return RaceBoard(sizes, dict.fromkeys(sizes, 100.0), 2025)


def test_confidence_racing_and_full_board():
    race = board()
    assert [len(wave) for wave in race.waves] == [16] * 4
    assert all(len(set(race.layers[c] for c in wave)) == 4 for wave in race.waves)
    parent = dict.fromkeys(race.sizes, 100.0)
    for delta, reject in ((1.0, True), (-1.0, False), (0.0, False)):
        values = {c: 100.0 + delta for c in race.waves[0]}
        assert (race.paired(values, parent)['lower_bound_pct'] > 0) == reject
    assert race.score(parent)['r_bal_pct'] == 0
    assert math.isclose(race.score(dict.fromkeys(parent, 99.0))['r_bal_pct'], 100 * math.log(0.99))


def test_uneven_calibration_waves():
    sizes = dict(zip(map(str, range(48)), [100] * 12 + [208] * 4 + [361] * 8 + [600] * 24))
    race = RaceBoard(sizes, dict.fromkeys(sizes, 20.0), 2026)
    assert sorted(tuple(sum(race.layers[c] == k for c in w) for k in range(4)) for w in race.waves) == [
        (4, 1, 3, 8), (4, 1, 3, 8), (4, 2, 2, 8)]


def test_existing_incumbent_error_is_returned():
    row = dict(valid=True, objective=11.0, progress=dict(first_feasible=dict(objective=12.0),
                                                       best_observed=dict(objective=10.0)))
    feedback = screening_feedback(row)
    assert feedback == dict(valid=False, error='returned tour worse than verified incumbent',
                            initial_objective=12.0, best_observed_objective=10.0, returned_objective=11.0)
    assert screening_feedback(dict(valid=False, error='ZeroDivisionError: division by zero'))['error'] == (
        'ZeroDivisionError: division by zero')


def test_exact_patch_and_ast_deduplication():
    source = 'def solve(instance, time_limit_s, seed, *, observer=None):\n    return {"solution": [0, 1]}\n'
    assert compose_solver(source, [{'old': '[0, 1]', 'new': '[1, 0]'}], 'change order').endswith('[1, 0]}\n')
    with pytest.raises(ValueError, match='AST'):
        compose_solver(source, [{'old': '[0, 1]', 'new': '[0,  1]'}], 'spacing')
    with pytest.raises(ValueError, match='exactly once'):
        compose_solver(source, [{'old': 'missing', 'new': 'anything'}], 'invalid anchor')


@pytest.mark.parametrize('script', ['open("secret")', 'import os', 'import sys', 'load_solver.__globals__',
                                    'getattr(load_solver, "__globals__")', 'value.gi_frame', 'import pathlib'])
def test_sandbox_rejects_external_access(script):
    with pytest.raises(ValueError):
        check_script(script)


def test_sandbox_rpc_and_timeout():
    def dispatch(op, args, remaining):
        if op == 'cases':
            return [{'id': 'a', 'instance': {'data': [1]}}]
        assert op == 'profile' and args[1] == 'a' and remaining > 0
        return {'valid': True}

    script = ('cases = get_diag_cases()\nassert profile_run("known", cases[0]["instance"])["valid"]\n'
              'cases[0]["instance"]["data"].append(2)\nassert get_diag_cases()[0]["instance"]["data"] == [1]\nprint("ok")')
    assert run_script(script, 5, dispatch)['pages'] == ['ok\n']
    assert 'timeout' in run_script('while True: pass', 0.4, dispatch)['error'].lower()


def test_vault_compares_only_full_board_and_keeps_parent_on_tie():
    parent = 'parent'
    assert choose_delivery(parent, 0.0, [dict(source_id='tie', r_bal_pct=0.0)]) == parent
    assert choose_delivery(parent, 0.0, [dict(source_id='x', r_bal_pct=-2.0),
                                        dict(source_id='y', r_bal_pct=-1.0)]) == 'x'


def test_real_diagnostic_worker_reports_quantities_and_leaf_lines():
    source = '''import time
def solve(instance, time_limit_s, seed, *, observer=None):
    observer([0, 1, 2, 3])
    stop = time.monotonic() + 0.10
    while time.monotonic() < stop:
        pass
    return {"solution": [0, 2, 1, 3]}
'''
    instance = dict(distance_matrix=[[0, 1, 4, 1], [1, 0, 1, 4], [4, 1, 0, 1], [1, 4, 1, 0]])
    result = measure_diagnostic(source, ObjectiveAdapter(TaskAdapter('tsp')), instance, 2.0, 2025, sample=True)
    feedback = screening_feedback(result)
    assert feedback == dict(valid=False, error='returned tour worse than verified incumbent',
                            initial_objective=4.0, best_observed_objective=4.0, returned_objective=10.0)
    assert result['sample_count'] > 0 and result['leaf_lines'][0]['line'] in (5, 6)


def test_tools_wave_limit_keeps_the_best_legal_full_measurement(tmp_path, monkeypatch):
    race = board()
    archive = Archive(tmp_path / 'training')
    journal = Archive(tmp_path / 'research')
    source = 'def solve(instance, time_limit_s, seed, *, observer=None):\n    return {"solution": [0, {}]}\n'
    parent = archive.source(source.replace('{}', '1'))
    measurements = []
    objectives = {}
    def evaluate(ids, cases):
        measurements.append((ids[0], len(cases)))
        return {sid: [dict(valid=True, objective=objectives[sid], progress=dict(first_feasible=dict(objective=100)))
                      for _ in cases] for sid in ids}
    materials = SimpleNamespace(cases={c: dict(geometry=c) for c in race.sizes})
    ledger = SimpleNamespace(objectives=lambda sid, b: [100.0] * len(b), evaluate=evaluate,
                             same_budget_relabels=lambda sid, cases: [dict(original=dict(valid=True),
                                 relabeled=dict(valid=True))] * len(cases))
    engine = SimpleNamespace(materials=materials, ledger=ledger, archive=archive)
    tools = WhiteboxTools(engine, journal, race, parent, None)
    monkeypatch.setattr(tools, '_short_batch', lambda *_: [dict(valid=True)] * 4)
    def attempt(n, objective):
        sid = tools.register_solver(source.replace('{}', str(n)))['source_id']
        objectives[sid] = objective
        return sid, tools.evaluate_candidate(sid, str(n))
    worse, early = attempt(2, 101.0)
    best, accepted = attempt(3, 97.0)
    other, also_accepted = attempt(4, 98.0)
    incomplete, at_limit = attempt(5, 99.0)
    assert early['status'] == 'early_rejected' and len(early['looks']) == 1
    assert accepted['status'] == also_accepted['status'] == 'vaulted'
    assert accepted['relabel']['pairs'] == 8
    assert 'task_completion' not in accepted and 'task_completion' not in also_accepted
    assert at_limit['status'] == 'wave_budget_exhausted'
    assert at_limit['task_completion']['value']['source_id'] == best
    assert len(measurements) == 12 and len(journal.of('race_vault')) == 2
    again = WhiteboxTools(engine, journal, race, parent, None)
    assert again.evaluate_candidate(incomplete, '5') == at_limit
    assert len(measurements) == 12


def test_delivery_is_locked_before_external_and_resume_skips_training(tmp_path, monkeypatch):
    from cef import run_ab_single_round as ab

    inputs = ab.setup_inputs('break_26r2', 2025, ab.load_fixtures(), ab.load_ab_fixtures(), 'verified')
    race = RaceBoard({cid: row['n'] for cid, row in inputs.cases.items()}, inputs.for_scoring, 2025)
    test_root = tmp_path / 'seed'
    calls = []

    def thesis(engine, *args):
        assert not (engine.root / 'external').exists()
        assert len(engine.ledger.objectives(inputs.parent, inputs.board)) == 48
        calls.append('thesis')
        return dict(source_id=inputs.parent)

    def external(out, source, *args):
        assert ab.read_json(out / 'delivery.json')['source_id'] == inputs.parent
        assert source == inputs.sources[inputs.parent]
        calls.append('external')
        if calls.count('external') == 1:
            raise RuntimeError('simulated interruption')
        return dict(solver=dict(valid=True))

    monkeypatch.setattr(ab.TrialLedger, '_measure',
                        lambda self, source, case: dict(valid=True, objective=100.0,
                                                        progress=dict(first_feasible=dict(objective=100.0))))
    monkeypatch.setattr(ab, 'run_thesis', thesis)
    monkeypatch.setattr(ab, 'score_external', external)
    params = (test_root, 'whitebox_race', 'break_26r2', 2025, 1, inputs, race, {}, {})
    with pytest.raises(RuntimeError, match='interruption'):
        ab.run_seed(*params)
    assert ab.run_seed(*params) == ab.run_seed(*params)
    assert calls == ['thesis', 'external', 'external']
