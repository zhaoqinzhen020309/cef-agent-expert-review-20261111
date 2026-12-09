import json
from fractions import Fraction
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import runCEFFCE_TSP as entry
from cef import run_cloud_suite as suite
from cef.cloud_results import compare_rulers, signed_rank


def test_eval_scopes_and_external_protocol(tmp_path, monkeypatch):
    rounds = [
        dict(round=0, champion='seed', candidates=[]),
        dict(round=1, champion='one', candidates=['one', 'rejected'],
             selection=dict(ranking=['one'], scores={'one': -2})),
        dict(round=2, champion='two', candidates=['two'],
             selection=dict(ranking=['two', 'one'], scores={'one': -2, 'two': -3})),
    ]
    archive = SimpleNamespace(of=lambda kind: rounds if kind == 'round' else [], read_source=lambda sid: sid)
    assert entry.benchmark_plan(archive, 'champion')[1] == ['two']
    assert entry.benchmark_plan(archive, 'elites')[1] == ['two', 'one']
    assert entry.benchmark_plan(archive, 'all')[1] == ['seed', 'one', 'rejected', 'two']
    binding = entry.test_binding(dict(entry.DEFAULT_PROFILE, seed=2026))
    assert len(binding['instances']) == 60 and set(binding['evaluation_seeds'].values()) == {2025}
    engine = SimpleNamespace(archive=archive, root=tmp_path, profile=dict(seed=2026, rounds=2, seconds=1, workers=2))
    measured = []

    def evaluate(source, config, test, output, **options):
        measured.append(source)
        assert config['solver_time_limit_s'] == 60
        assert config['evaluation_workers'] == 2 and test is binding
        return dict(valid=True, count=60, mean_gap_pct=0, cases=[])

    monkeypatch.setattr(entry, 'evaluate_snapshot', evaluate)
    assert entry.benchmark(engine, binding)
    summary = suite.load(tmp_path / 'external' / 'summary.json')
    assert measured == ['two', 'one']
    assert (summary['search_seed'], summary['evaluation_seed'], summary['eval_scope']) == (2026, 2025, 'elites')


def test_cloud_suite_resume_reuses_completed_seed(tmp_path, monkeypatch):
    folder = tmp_path / 'suite'
    runs = tmp_path / 'runs'
    monkeypatch.setattr(entry, 'OUTPUT', runs)
    attempts = []
    rulers = dict(rulers={'Reference': dict(cases={'x': dict(objective=99, reference=99)})})
    monkeypatch.setattr(suite, 'historical_rulers', lambda: rulers)
    cases = {'x': dict(objective=100, reference=99)}
    monkeypatch.setattr(suite, 'read_cases', lambda path: cases)

    def launch(command, **kwargs):
        seed = int(command[command.index('--seed') + 1])
        root = Path(command[command.index('--run-dir') + 1])
        assert root.name.startswith(f's{seed}_')
        attempts.append((seed, root))
        if len(attempts) == 2:
            raise subprocess.CalledProcessError(1, command)
        path = root / 'external' / 'summary.json'
        path.parent.mkdir(parents=True)
        score = float(seed - 2024)
        stages = [dict(round=n, champion='a', elites=['a'], training_scores={'a': -3}) for n in range(5)]
        metrics = dict(mean_gap_pct=score, by_city_count={k: dict(mean_gap_pct=score) for k in suite.BUCKETS[1:]})
        path.write_text(json.dumps(dict(suite='TSPLIB60', valid=True, evaluation_seed=2025,
                                        search_seed=seed, eval_scope='elites', comparison=stages,
                                        results={'a': metrics})), encoding='utf-8')

    monkeypatch.setattr(suite.subprocess, 'run', launch)
    with pytest.raises(subprocess.CalledProcessError):
        suite.run_suite(folder, [2025, 2026], 2, 'elites')
    assert suite.load(folder / 'summary.json')['complete'] is False
    assert not (folder / 'owner.lock').exists()
    assert suite.run_suite(folder, [2025, 2026], 4, 'elites') == 0
    assert [seed for seed, _ in attempts] == [2025, 2026, 2026]
    assert attempts[-1] == attempts[-2]
    report = suite.load(folder / 'summary.json')
    assert report['complete'] is True
    for metric in report['champion_gap'].values():
        assert (metric['mean_pct'], metric['sample_std_pct'], metric['n']) == (1.5, pytest.approx(2**-.5), 2)
    assert report['casewise_mean_wilcoxon']['Reference']['p_exact'] == '1'


def test_exact_signed_rank_and_casewise_average():
    assert signed_rank([0, -1, 1, -2, -3]) == (1.5, Fraction(3, 8))
    rulers = dict(rulers={'old': dict(cases={'x': dict(objective=101, reference=100)})})
    records = [{'x': dict(objective=length, reference=100)} for length in (100, 102)]
    score = compare_rulers(records, rulers)['old']
    assert (score['wins'], score['losses'], score['ties'], score['p_exact']) == (0, 0, 1, '1')
