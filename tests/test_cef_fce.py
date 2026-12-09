import math

import pytest

from cef.fce_rules import (
    antithesis, clean_solver, compare, early_regret, frontier_board, promotion, select_elites,
)


def test_signed_best_historical_reference_and_counterexample_thresholds():
    draft = [100.3] * 8 + [100] * 4
    first = [100] * 6 + [105] * 6
    second = [105] * 6 + [100] * 6
    result = antithesis(draft, {'a': first, 'b': second}, 12, 8)
    assert not result['confirmed'] and result['losses'] == 6
    assert result['references'] == ['a'] * 12
    assert antithesis(draft, {'c': [100] * 12}, 12, 8)['confirmed']
    assert compare([99, 100, 101], [100] * 3)['delta'] == pytest.approx(
        [math.log(.99), 0, math.log(1.01)])
    assert not antithesis([100.15] * 12, {'a': [100] * 12}, 12, 8)['confirmed']
    assert not antithesis([101] * 7 + [100] * 5, {'a': [100] * 12}, 12, 8)['confirmed']


def test_archive_uses_pair_majorities_and_rotates_stalled_parent():
    lengths = {'parent': [8, 8, 8], 'broad': [7, 7, 30], 'specialist': [9, 9, 5]}
    result = select_elites(lengths, [10] * 3, {'parent': 0, 'broad': 1, 'specialist': 0})
    assert result['ranking'] == ['broad', 'parent', 'specialist']
    assert result['champion'] == 'broad' and result['next_parent'] == 'parent'
    assert result['complement'] == 'specialist'
    assert select_elites(lengths, [10] * 3, dict(parent=3, broad=4, specialist=2))['next_parent'] == 'specialist'
    with pytest.raises(ValueError, match='complete'):
        select_elites({'parent': [8, None, 8]}, [10] * 3, {})


def test_paired_probe_measures_both_sides_and_only_reuses_same_call(tmp_path):
    from threading import Barrier
    from types import SimpleNamespace
    from cef.fce_measurements import TrainingLedger
    from cef.store import Archive

    ledger = object.__new__(TrainingLedger)
    ledger.profile = {'workers': 2}
    ledger.sources = SimpleNamespace(read_source=lambda sid: sid)
    ledger.records = {('parent', 'case'): {'objective': 42}}
    sync = Barrier(2, timeout=3)
    calls = []

    def measure(code, cid):
        calls.append((code, cid))
        sync.wait()
        return {'objective': 8 if code == 'draft' else 9}

    ledger._measure = measure
    journal = Archive(tmp_path)
    args = ('draft', {'case': 'parent'}, journal)
    assert ledger.paired_probe(*args, 'first')['case'] == [{'objective': 8}, {'objective': 9}]
    assert ledger.paired_probe(*args, 'first')['case'][1] == {'objective': 9}
    assert len(calls) == 2
    ledger.paired_probe(*args, 'second')
    assert len(calls) == 4 and ledger.records['parent', 'case']['objective'] == 42


def test_confirmed_external_counterexample_does_not_discard_board_winner():
    from types import SimpleNamespace
    from cef.fce import DEFAULT_PROFILE, FCE

    board = ['a', 'b', 'c']
    draft, parent = 'draft', 'parent'
    values = {'seed': [12] * 3, parent: [10] * 3, draft: [9] * 3}
    formal = promotion(values[draft], values[parent], values['seed'], [])
    candidate = dict(status='accepted_board', source_id=draft, formal=formal, diff='diff', hypothesis='test')
    engine = object.__new__(FCE)
    engine.round, engine.seed, engine.profile = 2, 'seed', DEFAULT_PROFILE
    engine.archive = SimpleNamespace(of=lambda kind: [], read_source=lambda sid: sid)
    engine.ledger = SimpleNamespace(evaluate=lambda *args: None, objectives=lambda sid, cases: values[sid],
                                    get=lambda *args: None)
    engine._historical_context = lambda completed: []
    engine._feedback = lambda *args: []
    engine._witness_traces = lambda *args: {}
    engine._refresh = lambda *args: (board, set(), [])
    engine._falsify = lambda *args: (parent, 'confirmed', dict(origin='external', cases=['w'], references=[parent]))

    def stage(role, *args, **kwargs):
        if role == 'thesis':
            return {'delivery': candidate}, SimpleNamespace(journal=SimpleNamespace(
                of=lambda kind: [{'candidate': candidate}]))
        assert role == 'synthesis'
        return {'blocker': 'no repair'}, SimpleNamespace(journal=SimpleNamespace(of=lambda kind: []))

    engine._stage = stage
    round_one = dict(round=1, champion=parent, board=board, protected=[], candidates=[parent],
                     selection=dict(ranking=[parent], champion=parent, next_parent=parent,
                                    stagnation_count={parent: 0}, complement=None))
    result = engine._round([round_one])
    assert result['elite_admissions'] == [draft]
    assert result['champion'] == result['selection']['next_parent'] == draft
    assert result['candidate_outcomes'][0]['archived'] is True


def test_board_and_synthesis_gates():
    parent, seed = [100] * 3, [110, 100, 100]
    assert promotion([99, 99, 100], parent, seed, [2])['accepted']
    assert not promotion([99, 99, 100.03], parent, seed, [2])['accepted']
    assert promotion([99, 99, 100], parent, seed, [], ([100.01], [100]))['accepted']
    assert not promotion([99, 99, 100], parent, seed, [], ([100.06], [100]))['accepted']
    assert not promotion([99, 100.1, 100.1], parent, seed, [])['accepted']


def test_board_protects_witnesses_and_evicts_only_spent_old_cases():
    old = list(range(64))
    scores = {i: (0, 0) if i < 40 else (1, 1) for i in old + list(range(64, 88))}
    board, protected = frontier_board(old, set(range(24)), list(range(64, 72)),
                                     list(range(72, 88)), scores, 32)
    assert len(board) == 64 and len(protected) == 32 and protected <= set(board)
    assert set(old) - set(board) == set(range(24, 40))


def test_early_regret_requires_real_checkpoint_or_early_return():
    def record(elapsed, checkpoint):
        return dict(valid=True, objective=10, solver_elapsed=elapsed, progress=dict(
            checkpoints=[dict(at_s=12, objective=checkpoint)]))
    assert early_regret(record(4, None), 60) == 0
    assert early_regret(record(52, 11), 60) == pytest.approx(math.log(1.1))
    assert early_regret(record(52, None), 60) is None


ENTRY = 'def solve(instance, time_limit_s, seed, *, observer=None):\n'

def test_static_checks_reject_orphans_and_simple_unreachable_code():
    assert clean_solver(ENTRY + '    return helper(instance)\ndef helper(instance):\n    return instance\n')
    with pytest.raises(ValueError, match='unused'):
        clean_solver(ENTRY + '    return instance\ndef dead():\n    return 4\n')
    with pytest.raises(ValueError, match='unreachable'):
        clean_solver(ENTRY + '    return instance\n    print(1)\n')
    with pytest.raises(ValueError, match='unreachable'):
        clean_solver(ENTRY + '    if False:\n        return 1\n    return instance\n')
    with pytest.raises(ValueError, match='unreachable guarded'):
        clean_solver(ENTRY + '    if seed < 4:\n        return 1\n'
                     '    if seed <= 3:\n        return 3\n    return instance\n')

def test_compact_worker_keeps_latest_verified_tour_beyond_64_callbacks():
    from cef.fce_measurements import TRACE_REQUEST
    from cef.runner import Runner
    from cef.stable_selection import ObjectiveAdapter
    from cef.tasks import TaskAdapter

    source = '''
import random
import time
def solve(instance, time_limit_s, seed, *, observer=None):
    rng = random.Random(seed)
    d = instance["distance_matrix"]
    n = len(d)
    candidates = [rng.sample(range(n), n) for _ in range(150)]
    candidates.sort(key=lambda r: sum(d[r[i]][r[(i+1)%n]] for i in range(n)), reverse=True)
    for route in candidates[:-1]:
        observer(route)
    time.sleep(.26)
    observer(candidates[-1])
    observer(event="phase_end", stage="search", iterations=len(candidates))
    return {"solution": candidates[-1]}
'''
    import random
    rng = random.Random(2025)
    n = 17
    matrix = [[rng.random() for _ in range(n)] for _ in range(n)]
    result = Runner(1).case(source, ObjectiveAdapter(TaskAdapter('tsp')),
                            {'distance_matrix': matrix}, 2025, research_request=TRACE_REQUEST)
    assert result['valid'], result
    assert result['progress']['observer_stats']['incumbent_improvements'] > 64
    assert result['progress']['phases'][-1]['iterations'] == 150
    assert result['progress']['checkpoints'][0]['objective'] > result['objective']
    assert early_regret(result, 1) > 0


def test_coordinate_storage_reconstructs_unrounded_distance_bit_for_bit(tmp_path):
    import numpy as np
    from cef.fce import DEFAULT_PROFILE
    from cef.fce_measurements import SyntheticTSP
    from cef.store import Archive

    archive = Archive(tmp_path / 'training')
    material = SyntheticTSP(tmp_path, DEFAULT_PROFILE, archive)
    src = ('import random\ndef generate(n_cities, seed, parameters):\n'
           '    rng = random.Random(seed)\n'
           '    return [(rng.random(), rng.random()) for _ in range(n_cities)]\n')
    [cid] = material.generate('test', src, {}, [1000], 'thousand city storage')
    file = tmp_path / 'coordinates' / (cid + '.npy')
    assert file.stat().st_size < 17_000
    points = material.load(cid)
    matrix = np.asarray(material.instance(cid)['distance_matrix'])
    expected = np.linalg.norm(points[:, None] - points[None, :], axis=2)
    assert np.array_equal(matrix.view(np.uint64), expected.view(np.uint64))
    relabelled = material.relabel(cid)
    assert material.distinct([cid, relabelled]) == [cid]
    assert not list(tmp_path.rglob('*.npz'))


def test_shared_attribute_policy_and_early_error():
    from cef.patch import check_source

    assert check_source(ENTRY + '    return sorted([0], key=instance.__getitem__)\n')
    assert check_source(ENTRY + '    return seed.__lt__(0)\n')
    for attr in ('__globals__', 'gi_frame', 'f_builtins'):
        with pytest.raises(ValueError, match=rf'line 2.*{attr}'):
            check_source(ENTRY + f'    return instance.{attr}\n')


def test_exception_guards_preserve_observer_and_rethrow():
    with pytest.raises(ValueError, match='line 2'):
        clean_solver(ENTRY + '    try:\n        helper()\n    except Exception:\n        pass\n'
                     'def helper():\n    return 1\n')
    with pytest.raises(ValueError, match='line 2'):
        clean_solver(ENTRY + '    try:\n        for x in instance:\n            x[0]\n'
                     '    except IndexError:\n        pass\n')
    assert clean_solver(ENTRY + '    try:\n        observer(instance)\n    except Exception:\n        pass\n')
    assert clean_solver(ENTRY + '    try:\n        budget = int(seed)\n        budget += 1\n'
                        '    except ValueError:\n        budget = 0\n    return budget\n')
    assert clean_solver(ENTRY + '    try:\n        observer(instance)\n    except (ValueError, Exception):\n'
                        '        if seed:\n            raise\n        else:\n            raise\n')


@pytest.mark.parametrize('exit_statement', ['return instance', 'break', 'continue'])
def test_finally_rejects_nested_control_flow_exit(exit_statement):
    source = ENTRY + (
        '    for city in instance:\n'
        '        try:\n            int(seed)\n'
        '        finally:\n            if city:\n'
        f'                {exit_statement}\n'
        '    return instance\n'
    )
    with pytest.raises(ValueError, match=r'line 7.*finally'):
        clean_solver(source)


def test_finally_does_not_inspect_exit_in_nested_function():
    source = ENTRY + (
        '    try:\n        int(seed)\n'
        '    finally:\n        def cleanup():\n            return seed\n'
        '        cleanup()\n    return instance\n'
    )
    assert clean_solver(source)


def test_optional_import_accepts_multiline_flag_setup():
    source = ('try:\n    import math\n    HAS_M = True\n'
              'except ImportError:\n    HAS_M = False\n'
              + ENTRY + '    return instance\n')
    assert clean_solver(source)


@pytest.mark.parametrize('handler', ['return instance', 'observer(instance)', 'raise ValueError()'])
def test_except_rejects_noncontract_handler_exits(handler):
    source = ENTRY + ('    try:\n        int(seed)\n'
                      f'    except ValueError:\n        {handler}\n'
                      '    return instance\n')
    with pytest.raises(ValueError, match=r'line 4.*except'):
        clean_solver(source)


def test_bare_reraise_accepts_computation_in_try_body():
    source = ENTRY + (
        '    try:\n        for city in instance:\n            helper(city)\n'
        '    except Exception:\n        if seed:\n            raise\n        raise\n'
        '    return instance\n'
        'def helper(city):\n    return city\n'
    )
    assert clean_solver(source)


def test_register_solver_rejects_finally_exit_before_source_is_stored():
    from unittest.mock import Mock
    from cef.fce_tools import ResearchTools

    tools = object.__new__(ResearchTools)
    tools.archive = Mock()
    tools.ledger = Mock()
    with pytest.raises(ValueError, match=r'line 5.*finally'):
        tools.register_solver(ENTRY + '    try:\n        int(seed)\n'
                              '    finally:\n        return instance\n')
    tools.archive.source.assert_not_called()
    tools.ledger.evaluate.assert_not_called()


def test_relabel_scores_use_matched_short_budget_and_penalize_invalid():
    from cef.fce_measurements import relabel_score

    assert relabel_score(100, [110, 110]) == 0
    assert relabel_score(100, [110, 121]) == pytest.approx(math.log(1.1))
    assert relabel_score(100, [90, 90]) == pytest.approx(math.log(100 / 90))
    assert relabel_score(100, [None, 100]) == 1


def test_same_pool_preserves_difficult_old_cases_and_releases_lowest_lock():
    board = list(range(4))
    scores = {0: (.1, 100), 1: (.3, 0), 2: (.2, 0), 3: (.4, 0), 4: (.05, 0), 5: (.5, 0)}
    chosen, locked = frontier_board(board, {0, 1}, [5], [3, 4, 5], scores, 2, in_board_witnesses=[2])
    assert set(chosen) == {1, 2, 3, 5}
    assert locked == {1, 5}


def test_in_board_repair_is_counted_once():
    # One board win offsets one board loss. Duplicating the witness would reject it.
    result = promotion([98, 100.04], [100, 100], [100, 100], [],
                       dict(origin='in_board', new=[100.04], old=[100]))
    assert result['accepted']
    assert result['combined']['wins'] == result['combined']['losses'] == 1


def test_generator_refuses_corner_clipping_duplicate_loop():
    from cef.instance_design import check_generator

    with pytest.raises(ValueError, match='affine'):
        check_generator('def generate(n_cities, seed, parameters):\n'
                        '    while key in seen:\n        x = min(1, max(0, x + 0.1))\n')


@pytest.mark.parametrize(('batches', 'fallback', 'expected', 'count'), [
    ([{'valid': False, 'draft_failures': [{'case': 'x'}]}], None, 'parent', 0),
    ([{'valid': False, 'draft_failures': []}], {'valid': True, 'confirmed': False}, 'draft', 1),
    ([], {'valid': False, 'confirmed': False}, 'parent', 1),
    ([], {'valid': True, 'confirmed': True}, 'parent', 1),
    ([{'valid': True, 'confirmed': False}], None, 'draft', 0),
])
def test_zero_valid_batches_respect_draft_fault_and_only_one_fallback(batches, fallback, expected, count):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cef.fce import DEFAULT_PROFILE, FCE

    engine = object.__new__(FCE)
    engine.profile = DEFAULT_PROFILE
    engine.archive = SimpleNamespace(read_source=lambda sid: sid)
    tools = Mock()
    tools.journal.of.return_value = batches
    tools.generate_cases.return_value = {'cases': [{'id': str(i)} for i in range(12)]}
    tools.measure_counterexamples.return_value = fallback
    engine._stage = Mock(return_value=({'blocker': 'test'}, tools))
    champion, _, witness = engine._falsify(
        dict(source_id='draft', diff='diff'), dict(incumbent_source='parent', history=[]),
        dict(parent='parent', elites=['seed', 'ancestor', 'parent']), {})
    assert champion == expected and witness is None
    assert tools.measure_counterexamples.call_count == count
    assert engine._stage.call_args.kwargs['elites'] == ['parent']
    assert engine._stage.call_args.args[1]['historical_pool'] == ['parent']
    if count:
        sizes = tools.generate_cases.call_args.args[2]
        assert len(sizes) == 12 and sizes[0] == 100 and sizes[-1] == 1000
        assert tools.measure_counterexamples.call_args.kwargs['host_fallback'] is True


def test_antithesis_submission_requires_valid_evidence(tmp_path):
    from types import SimpleNamespace

    from cef.fce_tools import ResearchTools
    from cef.store import Archive

    journal = Archive(tmp_path)
    engine = SimpleNamespace(materials=SimpleNamespace(cases={}), ledger=None, archive=None)
    tools = ResearchTools(engine, 'antithesis', journal, board=[], parent='p', elites=['p'])
    journal.add('counterexample', dict(valid=False, confirmed=False))
    with pytest.raises(ValueError, match='valid paired batch'):
        tools.submit_candidate(reason='invalid')
    journal.add('counterexample', dict(valid=True, confirmed=True))
    assert tools.submit_candidate(reason='done')['value']['confirmed_count'] == 1


def test_formal_attempts_are_durable_and_return_best_split(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cef.fce_tools import ResearchTools
    from cef.store import Archive

    sources = Archive(tmp_path / 'sources')
    journal = Archive(tmp_path / 'research')
    parent = sources.source(ENTRY + '    return instance\n')
    ids = [sources.source(ENTRY + f'    return seed + {i}\n') for i in range(2)]
    board = [f'case{i}' for i in range(64)]
    tests = [dict(accepted=False, complete_board=True, candidate_score_pct=s, parent_score_pct=0,
                  board=dict(losses=1, per_case_pct=[0.1] + [0] * 63)) for s in (-2, -1)]
    engine = SimpleNamespace(
        archive=sources, profile=dict(min_pairs=8), ledger=None, _formal=Mock(side_effect=tests),
        materials=SimpleNamespace(cases={c: dict(geometry=c) for c in board},
                                  describe=lambda cases: [dict(id=c, n=100, hypothesis='fixture') for c in cases]))
    for i, sid in enumerate(ids):
        journal.add('registered_solver', sid)
        journal.add('solver_probe', dict(id=str(i), source_id=sid, valid_pairs=8,
                                        stats=dict(mean_delta=-1, wins=8, losses=0)))
    tools = ResearchTools(engine, 'thesis', journal, board=board, parent=parent, elites=[parent])
    first = tools.whole_solver_decision(ids[0], ['0'], 'first')
    assert 'task_completion' not in first
    assert first['worst_losses'][0]['id'] == 'case0'
    resumed = ResearchTools(engine, 'thesis', Archive(journal.root), board=board, parent=parent, elites=[parent])
    assert resumed.formal_attempts == 1 and resumed.best_split_draft['source_id'] == ids[0]
    assert resumed.whole_solver_decision(ids[0], ['0'], 'replay') == first
    second = resumed.whole_solver_decision(ids[1], ['1'], 'second')['task_completion']['value']
    assert second['status'] == 'split_draft' and second['source_id'] == ids[0]
    assert engine._formal.call_count == 2


def test_short_relabel_runs_use_10s_and_original_permutation_objective(tmp_path):
    from types import SimpleNamespace

    from cef.fce_measurements import TrainingLedger
    from cef.stable_selection import ObjectiveAdapter
    from cef.store import Archive
    from cef.tasks import TaskAdapter

    d = [[0, 1, 2, 4], [1, 0, 4, 1], [2, 4, 0, 1], [4, 1, 1, 0]]
    instance = dict(distance_matrix=d)
    adapter = ObjectiveAdapter(TaskAdapter('tsp'))
    materials = SimpleNamespace(adapter=adapter, instance=lambda cid: instance)
    profile = dict(seconds=60, workers=1, seed=2025)
    sources = Archive(tmp_path / 'source')
    sid = sources.source(ENTRY + '    return instance\n')
    ledger = TrainingLedger(tmp_path, profile, materials, sources)
    ledger.records[sid, 'cid'] = dict(self_regret=0, objective=5)
    actual = []

    def mock_short(code, received_adapter, relabelled, seed):
        actual.append((ledger.relabel_runner.limit, seed, relabelled))
        # Pick the same physical cycle on both relabelled graphs by minimizing
        # over every permutation, which the adapter measures independently.
        from itertools import permutations
        route = min(permutations(range(4)), key=lambda r: received_adapter.objective(relabelled, r))
        return dict(valid=True, solution=list(route), error=None)

    ledger.relabel_runner.case = mock_short
    ledger.measure_relabels(sid, ['cid'])
    ledger.measure_relabels(sid, ['cid'])
    assert [r[0] for r in actual] == [10, 10]
    assert actual[0][1] != actual[1][1] and all(r[2] != instance for r in actual)
    assert [x['objective'] for x in ledger.relabels[sid, 'cid']['probes']] == [5, 5]
    assert ledger.difficulty(sid, 'cid') == dict(relabel_trap=0, hardness=0)


def test_restricted_worker_accepts_read_slot_without_launching_for_blocked_attributes():
    from cef.runner import Runner
    from cef.stable_selection import ObjectiveAdapter
    from cef.tasks import TaskAdapter

    runner = Runner(2)
    adapter = ObjectiveAdapter(TaskAdapter('tsp'))
    instance = {'distance_matrix': [[0, 1, 2], [1, 0, 1], [2, 1, 0]]}
    allowed = ENTRY + '    return {"solution": sorted(range(3), key=instance["distance_matrix"][0].__getitem__)}\n'
    ok = runner.case(allowed, adapter, instance, 2025)
    assert ok['valid'] and ok['objective'] == 4
    denied = runner.case(ENTRY + '    return instance.gi_frame\n', adapter, instance, 2025)
    assert not denied['started'] and 'line 2' in denied['error'] and 'gi_frame' in denied['error']


def test_single_witness_requires_seven_distinct_nonwitness_pairs(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from cef.fce_tools import ResearchTools
    from cef.store import Archive

    journal = Archive(tmp_path)
    parent = journal.source(ENTRY + '    return instance\n')
    candidate = journal.source(ENTRY + '    return seed\n')
    board = [f'case{i}' for i in range(8)]
    engine = SimpleNamespace(archive=journal, ledger=None, profile=dict(min_pairs=8),
                             materials=SimpleNamespace(cases={c: dict(geometry=c) for c in board}),
                             _formal=Mock(return_value={'accepted': True}))
    witness = dict(origin='in_board', cases=[board[0]], references=[parent])
    journal.add('registered_solver', candidate)
    for n in (7, 8):
        journal.add('solver_probe', dict(id=str(n), source_id=candidate, pairs=[
            dict(case=c, delta=0.0, self_regret=0.0) for c in board[:n]]))
    tools = ResearchTools(engine, 'synthesis', journal, board=board, parent=parent, elites=[parent], witness=witness)
    with pytest.raises(ValueError, match='1 distinct witness pairs and 7 distinct'):
        tools.whole_solver_decision(candidate, ['7'], 'partial coverage')
    assert tools.formal_attempts == 0
    result = tools.whole_solver_decision(candidate, ['8'], 'full coverage')
    assert result['task_completion']['value']['status'] == 'accepted_board'
    assert engine._formal.call_count == 1


def test_cli_changes_workers_when_resuming_interrupted_training(tmp_path, monkeypatch, capsys):
    import runCEFFCE_TSP as cli
    from cef.tool_session import ToolSession

    output = tmp_path.resolve() / 'runs'
    run = output / 'test-run'
    args = ['--step', '0', '--run-dir', str(run)]
    manifest = run / 'fce_manifest.json'
    workers_seen = []

    def cold(engine):
        workers_seen.append(engine.profile['workers'])
        engine._stage('cold', {}, board=[], parent=engine.seed, elites=[engine.seed])
        return dict(champion=engine.seed, board=[], protected=[])

    def run_session(session):
        if workers_seen[-1] == 2:
            raise InterruptedError('test interruption')
        return {}

    monkeypatch.setattr(cli, 'OUTPUT', output)
    monkeypatch.setattr(cli, 'load_env', lambda path: None)
    monkeypatch.setattr(cli.FCE, '_model', lambda *args: None)
    monkeypatch.setattr(cli.FCE, '_cold', cold)
    monkeypatch.setattr(ToolSession, 'run', run_session)

    with pytest.raises(InterruptedError, match='test interruption'):
        cli.main([*args, '--workers', '2'])
    initial = cli._json(manifest)
    assert initial['profile']['workers'] == 2

    assert cli.main([*args, '--workers', '4']) == 0
    assert workers_seen == [2, 4]
    assert cli._json(manifest) == dict(initial, profile=dict(initial['profile'], workers=4))
    assert cli.main([*args, '--dry-run']) == 0
    assert '4 workers' in capsys.readouterr().out

