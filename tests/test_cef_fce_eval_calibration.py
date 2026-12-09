import numpy as np
import pytest

from cef import run_eval_calibration as calibration
from cef.eval_calib_fixtures import load_fixtures


def test_portable_fixtures_and_seed_compatible_jobs():
    fixtures = load_fixtures()
    calibration.validate_fixtures(fixtures)
    assert len(fixtures['sources']) == 12
    assert len(fixtures['truth']) == 15
    assert len(fixtures['cases']) == 48 and len(fixtures['int_cases']) == 16
    plan = calibration.synthetic_jobs(fixtures)
    for label, cid in plan['route_required']:
        assert (label, cid) in plan['continuous']
    assert len(plan['integer']) == 80
    assert len(plan['route_required']) == 64
    assert len(plan['continuous']) + sum(len(x) for x in plan['reused'].values()) == 576


def test_exact_euc2d_and_objective_sign():
    points = np.array([[0., 0.], [.00005, 0.], [0., .00016]])
    floating = calibration.distance_matrix(points, integer=False)
    integer = calibration.distance_matrix(points, integer=True)
    assert floating[0, 1] == .00005
    assert integer.tolist() == [[0, 1, 2], [1, 0, 2], [2, 2, 0]]
    assert calibration.pair_stats([10., 4., 6.], [11., 4., 5.])['record'] == [1, 1, 1]


def test_resume_skips_valid_cells_and_keeps_invalid_checkpoint(tmp_path):
    keys = [('A', 'x'), ('A', 'y')]
    calls = []

    def measure(key):
        calls.append(key)
        if key[1] == 'y' and calls.count(key) == 1:
            return {'valid': False, 'error': 'planned worker failure'}
        return {'valid': True, 'objective': 1.}

    with pytest.raises(RuntimeError, match='invalid'):
        calibration.run_missing(tmp_path, 'continuous', keys, 1, measure)
    assert (tmp_path / 'continuous/A/x.json').is_file()
    assert (tmp_path / 'continuous/A/y.failed.json').is_file()
    assert calibration.run_missing(tmp_path, 'continuous', keys, 1, measure)[keys[-1]]['objective'] == 1.
    assert calls == [keys[0], keys[1], keys[1]]


def test_old_fixed_solver_actual_runner():
    fixtures = load_fixtures()
    source = fixtures['sources']['old_fix_F4']['source']
    pts = np.array([[i % 6, i // 6 + (i % 3) / 7] for i in range(24)], dtype=float)
    instance = {'distance_matrix': calibration.distance_matrix(pts, integer=True).tolist(), 'reference': 1}
    result = calibration.measure_one(source, instance, 2025, seconds=.08, keep_route=True)
    assert result['valid'], result
    assert sorted(result['route']) == list(range(len(pts)))


def test_protocol_rejects_different_cpu_and_strict_reboot(tmp_path):
    same = dict(cpu='model', workers=16, boot='one', strict=True)
    path = tmp_path / 'freeze.json'
    calibration.freeze(path, same, dry_run=False)
    calibration.freeze(path, same, dry_run=True)
    with pytest.raises(ValueError, match='identity changed'):
        calibration.freeze(path, dict(same, boot='two'), dry_run=True)
    with pytest.raises(ValueError, match='identity changed'):
        calibration.freeze(path, dict(same, cpu='changed'), dry_run=True)


def test_selector_stage_uses_real_history_and_restricts_integer_pool():
    fixtures = load_fixtures()
    panel = {s: calibration.external_scores(fixtures['truth'][s]['cases'])
             for s in fixtures['sources'] if s != calibration.BASELINE}
    # Dense and integer measurements are synthetic test doubles. The historical replay is real.
    continuous = {s: {c: 20 + i for c in fixtures['cases']} for i, s in enumerate(fixtures['sources'])}
    integer = {s: {c: 10_000 * continuous[s][c] for c in fixtures['int_cases']}
               for s in (*calibration.INTEGER_SOLVERS, calibration.BASELINE)}
    rescored = {s: integer[s] for s in calibration.INTEGER_SOLVERS}
    report = calibration.selector_stage(fixtures, panel, continuous, integer, rescored)
    history = report['historical']['2026']
    assert history['common_count'] == 88
    assert history['rules']['S0_SlideLast']['selected'] == '26_R4_synth_c454137b'
    assert history['rules']['S1_FullRaw']['selected'] == '26_R2_4d37641b'
    assert history['rules']['S1_FullRaw']['spearman'] == pytest.approx(.8)
    assert len(report['dense_biased_simulations']) == 72
    window = report['dense_biased_simulations'][0]
    assert len(set(window['cases'])) == sum(window['quotas']) == 12
    assert list(report['integer_diagnostics']['continuous_rules']['S1_FullRaw']['ranking']) == [
        s for s in report['dense_48']['S1_FullRaw']['ranking'] if s in calibration.INTEGER_SOLVERS]
