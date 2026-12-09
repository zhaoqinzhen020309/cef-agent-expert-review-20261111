"""New protocol starts a separate source-bound run; checks never need SCIP/API."""
import copy
from pathlib import Path
from unittest.mock import patch

from runCEFAuto import CONFIG
from scripts.cef_alternating_launcher import build_auto_config, main


def settings():
    value = copy.deepcopy(CONFIG)
    value.update(training_protocol='relative_baseline_dynamic_v1',
                 training_city_counts=[100, 500, 1000], baseline_benchmark=None)
    return value


def test_relative_launch_does_not_require_native_reference_backend(tmp_path):
    with patch('cef.reference_windows.backend_manifest', side_effect=AssertionError('SCIP forbidden')):
        config, test = build_auto_config(settings(), tmp_path / 'fresh', 2025)
    assert config['training_protocol'] == 'relative_baseline_dynamic_v1'
    assert config['data_manifest']['training_protocol'] == config['training_protocol']
    assert config['relative_baseline_source'] == config['warm_start_receipt']
    assert config['alternating_data_config']['training_city_counts'] == [100, 500, 1000]
    assert not config.get('reference_backend_manifest')
    assert len(config['data_manifest']['train']) == 128
    assert len(test['instances']) == 29  # separate external-suite expansion is explicit


def test_relative_check_is_offline_and_prints_correct_training_units(tmp_path, capsys):
    value = settings()
    value['output_dir'] = tmp_path
    with patch('cef.reference_windows.ensure_backend_ready', side_effect=AssertionError('No backend')):
        assert main(value, ['--check']) == 0
    output = capsys.readouterr().out
    assert 'relative_baseline_dynamic_v1' in output
    assert '100, 500, 1000' in output
    assert 'metric=reference gap percent' not in output
    assert not list(tmp_path.glob('tsp_*'))


def test_relative_branch_can_bind_full_approved_tsplib60_without_scores(tmp_path):
    value = settings()
    value['external_suite'] = 'TSPLIB60'
    config, test = build_auto_config(value, tmp_path / 'fresh', 2025)
    assert len(test['instances']) == 60
    assert config['data_manifest']['test'] == test['instances']
    assert not any(row['id'] == 'linhp318' for row in test['instances'])
    assert all('solution' not in row and 'gap_pct' not in row for row in test['instances'])


def test_initial_baseline_preparation_is_batched_and_preserves_order(tmp_path):
    from types import SimpleNamespace
    from cef.alternating import AlternatingEngine
    engine = object.__new__(AlternatingEngine)
    engine.config = {'training_protocol': 'relative_baseline_dynamic_v1',
                     'evaluation_seed_manifest': {'a': 2025, 'b': 2025}}
    engine.workers = 8
    engine.shared_measurements = SimpleNamespace(contract=lambda _: {})
    engine.archive = SimpleNamespace(root=tmp_path)
    rows = [{'id': 'a'}, {'id': 'b'}]
    with patch('cef.relative_baseline.prepare_row', side_effect=lambda e, r, **k: dict(r, training_baseline={'objective': 10})) as prep:
        result = engine.prepare_training_rows(rows)
    assert [r['id'] for r in result] == ['a', 'b']
    assert prep.call_count == 2
    assert all(call.kwargs['contract']['active_parallel_cases']==2 for call in prep.call_args_list)
    assert rows == [{'id': 'a'}, {'id': 'b'}]
