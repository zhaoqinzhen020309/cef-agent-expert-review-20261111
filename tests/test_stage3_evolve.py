import math
from types import SimpleNamespace

import pytest

from cef.fce_measurements import TrainingLedger
from cef.fce_rules import clean_solver
from cef.fce_whitebox_race import RaceBoard
from cef.fce_whitebox_sandbox import check_script, run_script
from cef.fce_whitebox_tools import WhiteboxTools, race_schemas
from cef.store import Archive


SOURCE = """def solve(instance, time_limit_s, seed, *, observer=None):
    route = [0, 1]
    if observer is not None:
        observer(route)
    return {'solution': route}
"""


def test_sandbox_safe_imports_and_single_argument_type():
    script = """
import math, random, time, collections, heapq, bisect, itertools, statistics, copy
from statistics import mean as _mean
_t = time.monotonic()
_i = _mean(copy.copy([2, 4]))
assert type(_i) is int
assert isinstance(_i, int)
print(repr(2 * math.sqrt(_i * _i)))
"""
    assert run_script(script, 5, lambda *_: None)['pages'] == ['6.0\n']


@pytest.mark.parametrize('script', [
    "import os", "from time import __dict__", "type('T', (), {})",
    "factory = type", "eval('1')", "exec('pass')", "open('secret')",
    "from random import _os", "get_diag_cases.__globals__", "value.gi_frame",
])
def test_sandbox_denies_dangerous_operations(script):
    with pytest.raises(ValueError):
        check_script(script)


def test_solver_rejects_bare_observer_exception():
    source = SOURCE.replace('        observer(route)', '        try:\n            observer(route)\n        except:\n            pass')
    with pytest.raises(ValueError, match='except'):
        clean_solver(source)
    clean_solver(source.replace('except:', 'except ValueError:'))
    clean_solver(source.replace('pass', 'raise'))


@pytest.mark.parametrize('field,bad', [('hardware_tag', 'other'), ('seconds', 59), ('seed', 2026), ('workers', 2)])
def test_measurement_identity_blocks_cross_directory_reuse(tmp_path, field, bad):
    profile = dict(seconds=60, seed=2025, workers=1, hardware_tag='local')
    materials = SimpleNamespace(adapter=None)
    archive = Archive(tmp_path / 'training')
    original = TrainingLedger(tmp_path / 'first', profile, materials, archive)
    other = TrainingLedger(tmp_path / 'second', dict(profile, **{field: bad}), materials, archive)
    with pytest.raises(ValueError, match='measurement identity'):
        other.import_cache(original)
    with pytest.raises(ValueError, match='measurement identity'):
        TrainingLedger(tmp_path / 'first', dict(profile, **{field: bad}), materials, archive)


def test_log_ratio_counts_each_case_and_t_bound():
    from cef.fce_whitebox_race import log_ratio_pct
    values = {'a': 5, 'b': 20}
    assert log_ratio_pct(values, {'a': 10, 'b': 10}) == pytest.approx(0, abs=1e-12)
    sizes = dict(zip(map(str, range(64)), [100, 208, 361, 600] * 16))
    base = dict.fromkeys(sizes, 100.0)
    race = RaceBoard(sizes, base, 7)
    rows = {case: 100 * math.exp((2.02 + (math.sqrt(15) if i % 2 else -math.sqrt(15))) / 100)
            for i, case in enumerate(race.waves[0])}
    first = race.paired(rows, base)
    assert first['mean_pct'] - 1.96 * first['standard_error_pct'] > 0
    assert first['lower_bound_pct'] < 0


def test_failed_relabel_cannot_enter_vault(tmp_path, monkeypatch):
    sizes = dict(zip(map(str, range(64)), [100, 208, 361, 600] * 16))
    race = RaceBoard(sizes, dict.fromkeys(sizes, 100.0), 7)
    archive = Archive(tmp_path / 'training')
    journal = Archive(tmp_path / 'research')
    parent = archive.source(SOURCE)
    cases = []
    def relabel(sid, selected):
        cases.extend(selected)
        return [dict(case=c, original=dict(valid=True), relabeled=dict(valid=c != selected[0],
                     error='returned solution worse than verified incumbent')) for c in selected]
    def evaluate(ids, selected):
        return {ids[0]: [dict(valid=True, objective=98, progress=dict(first_feasible=dict(objective=100)))
                         for _ in selected]}
    ledger = SimpleNamespace(objectives=lambda sid, items: [100.0] * len(items),
                             evaluate=evaluate, same_budget_relabels=relabel)
    materials = SimpleNamespace(cases={c: dict(geometry=c) for c in sizes})
    tools = WhiteboxTools(SimpleNamespace(materials=materials, ledger=ledger, archive=archive),
                          journal, race, parent, None)
    monkeypatch.setattr(tools, '_short_batch', lambda *_: [dict(valid=True)] * 4)
    sid = tools.patch_solver(parent, [dict(old='[0, 1]', new='[1, 0]')], 'swap')['source_id']
    result = tools.evaluate_candidate(sid, 'swap')
    assert result['status'] == 'failed_relabel'
    assert len(cases) == 8
    assert result['relabel']['failed'] == 1
    assert not journal.of('race_vault')
    assert tools.finalize_round()['task_completion']['value']['source_id'] == parent


def test_blackbox_schemas_exclude_diagnostic_capabilities():
    names = {tool['function']['name'] for tool in race_schemas(mode='blackbox')}
    assert 'whitebox_run' not in names
    assert 'inspect_case' not in names
    assert 'evaluate_candidate' in names


def test_pool_selects_the_best_scored_parent_despite_the_trial_count():
    from cef.stage3_rules import select_primary

    pool = dict(primary=dict(values={'a': 10, 'b': 10}, ast_nodes=30),
                specialist=dict(values={'a': 6, 'b': 20}, ast_nodes=42),
                weak=dict(values={'a': 11, 'b': 20}, ast_nodes=25))
    assert select_primary(pool, 'minimize') == 'primary'
    assert select_primary(pool, 'minimize', tried={'primary': 1}) == 'primary'


@pytest.mark.parametrize('task,mode', [('fssp', 'blackbox'), ('cvrp', 'exec_aware'), ('tsp', 'best_of_n')])
def test_stage3_output_cap_and_two_round_mock(tmp_path, task, mode, monkeypatch):
    from cef.stage3_evolve import main, stage3_model_config
    from cef.tasks import TaskAdapter

    def refuse_legacy_seed(self):
        pytest.fail('zero initialization must not read a local seed')

    monkeypatch.setattr(TaskAdapter, 'seed_source', refuse_legacy_seed)
    assert stage3_model_config()['tool_max_output_tokens'] == 65536
    with pytest.raises(SystemExit):
        main(['--dry-run', '--max-output-tokens', '16384'])
    arguments = ['--dry-run', '--task', task, '--mode', mode, '--rounds', '2', '--max-case-evals',
                 '320', '--workers', '4', '--run-dir', str(tmp_path / 'run')]
    result = main(arguments)
    assert main(arguments) == result
    assert len(result['initializations']) == 3
    assert len(result['rounds']) == 2
    assert result['budget']['case_evals'] == 320
    assert result['source_id'] == result['ranking'][0]['source_id']
    instance_key = 'processing_times' if task == 'fssp' else 'distance_matrix'
    initial = Archive(tmp_path / 'run/initial/01/session', read_only=True).of('identity')[0]
    assert f'instance["{instance_key}"]' in initial['system']
    assert 'if observer is not None: observer(solution)' in initial['system']
    for number in (1, 2):
        session = Archive(tmp_path / 'run' / 'rounds' / str(number).zfill(2) / 'session', read_only=True)
        loaded = session.of('identity')[0]
        assert f'instance["{instance_key}"]' in loaded['system']
        assert 'if observer is not None: observer(solution)' in loaded['system']
        names = {item['function']['name'] for item in loaded['tools']}
        assert ('whitebox_run' in names) == (mode == 'exec_aware')
        payload = loaded['payload']
        assert ('archive_summary' in payload) == (mode == 'exec_aware')
        if mode == 'best_of_n':
            assert 'parent' not in payload and 'patch_solver' not in names
        for tool in session.of('tool_completed'):
            if tool['call']['function']['name'] == 'evaluate_on_dev':
                result = tool['result']
                assert set(result['budget_status']) == {'turns_remaining', 'case_evals_remaining', 'tokens_remaining'}
                if mode != 'exec_aware':
                    assert set(result) <= {'source_id', 'valid', 'relative_best', 'task_completion',
                                           'budget_status', 'budget_reminder'}
                    assert result['valid']
                else:
                    assert result['status'] == 'submitted'
                    assert 'legal_cases' in result



def test_cache_import_requires_a_bound_measurement_receipt(tmp_path):
    profile = dict(seconds=60, seed=2025, workers=1, hardware_tag='local')
    material = SimpleNamespace(adapter=None)
    sources = Archive(tmp_path / 'sources')
    ledger = TrainingLedger(tmp_path / 'dest', profile, material, sources)
    other = TrainingLedger(tmp_path / 'from', profile, material, sources)
    row = dict(source='s', case='x', seconds=60, seed=2025, record=dict(valid=True, objective=1))
    other.archive.add('measurement', row)
    assert ledger.import_cache(other) == {('s', 'x'): row['record']}
    assert ledger.get('s', 'x') == row['record']
    legacy = Archive(tmp_path / 'legacy' / 'measurements')
    legacy.add('measurement', row)
    with pytest.raises(ValueError, match='measurement identity'):
        ledger.import_cache(legacy)
    with pytest.raises(ValueError, match='measurement identity'):
        TrainingLedger(tmp_path / 'legacy', profile, material, sources)


def test_compact_tie_break_is_used_by_delivery():
    from cef.fce_whitebox_race import choose_delivery
    candidates = [
        dict(source_id='short', r_bal_pct=5e-13, source_lines=4, ast_nodes=20),
        dict(source_id='long', r_bal_pct=0.0, source_lines=5, ast_nodes=18),
        dict(source_id='too_worse', r_bal_pct=2e-12, source_lines=1, ast_nodes=14),
    ]
    assert choose_delivery('parent', 0, candidates, parent_complexity=dict(source_lines=6, ast_nodes=30)) == 'short'


def test_nested_type_cannot_construct_a_metaclass():
    result = run_script("type(type(1))('T', (), {})", 5, lambda *_: None)
    assert 'metaclass access' in result['error']

def test_production_tsp_reuses_frozen_board_geometry_only():
    from cef.ab_single_round_fixtures import load_ab_fixtures
    from cef.stage3_evolve import Stage3Materials
    material = Stage3Materials('tsp', 2025, dry_run=False)
    frozen = load_ab_fixtures()['cold']['2025']
    assert list(material.cases) == frozen['board']
    case = frozen['board'][0]
    assert material.cases[case]['seed'] == frozen['cases'][case]['seed']
    assert sorted(material.cases[case]) == ['data_seed', 'geometry', 'n', 'seed']
    matrix = material.instance(case)['distance_matrix']
    assert len(matrix) == material.cases[case]['n']


def test_token_crossing_refuses_tool_dispatch(tmp_path):
    from cef.stage3_evolve import Stage3Budget, Stage3Session
    from cef.tool_session import TaskBlocked
    def dispatch(*args):
        pytest.fail('an over-budget response executed a tool')
    model = SimpleNamespace(config={})
    budget = Stage3Budget(Archive(tmp_path / 'budget'), total=10)
    session = Stage3Session(tmp_path, model, race_schemas(mode='blackbox'), dispatch,
                            role='thesis', system='test', payload={}, budget=budget, token_limit=10)
    session._record_model_usage(dict(turn=1), dict(usage=dict(prompt_tokens=11, completion_tokens=0)), 'completed')
    with pytest.raises(TaskBlocked, match='before tool dispatch'):
        session._consume({}, 1, {})
