import pytest

from cef.eval_calib_selectors import bucket, evaluate_selectors


def evaluate(lengths, cities, truth, *, last=None):
    full = list(cities)
    return evaluate_selectors(lengths, dict.fromkeys(full, 100.0), cities, full,
                              full if last is None else last, truth)


def test_condorcet_and_balancing_can_select_different_solvers():
    cities = {'a1': 150, 'a2': 160, 'a3': 199, 'b': 1000}
    lengths = {'A': dict(zip(cities, [90, 90, 90, 120])), 'B': dict.fromkeys(cities, 100)}
    result = evaluate(lengths, cities, {'A': .60, 'B': .25}, last=['b'])
    assert result['S0_SlideLast']['selected'] == 'B'
    assert result['S0_SlideLast']['scale_counts'] == [0, 0, 0, 1]
    assert result['S1_FullRaw']['selected'] == 'A'
    assert result['S1_FullRaw']['spearman'] == -1
    assert result['S1_FullRaw']['kendall_tau'] == -1
    assert result['S1_FullRaw']['pairwise_inversion_pct'] == 100
    assert result['S1_FullRaw']['top1_regret_pp'] == pytest.approx(.35)
    assert result['S3_ScaleBalanced']['selected'] == 'B'
    assert result['MinimaxScaleRegret']['selected'] == 'B'
    assert result['MinimaxScaleRegret']['max_scale_regret_pct']['B'] == pytest.approx(100 / 9)
    assert result['ScaleBorda']['selected'] == 'B'
    assert result['ScaleBorda']['scale_borda_rank']['A'] == pytest.approx(1.5)


def test_deadzone_replaces_small_win_with_tie_and_reports_width():
    cities = {'a': 150, 'b': 1000}
    lengths = {'A': {'a': 99.995, 'b': 99.98}, 'B': dict.fromkeys(cities, 100)}
    result = evaluate(lengths, cities, {'A': .25, 'B': .60})
    narrow = result['S2_Deadzone_1e-4']['matches'][0]
    wide = result['S4_ScaleBalanced_Deadzone_5e-4']['matches'][0]
    assert (narrow['wins'], narrow['losses'], narrow['ties']) == (1, 0, 1)
    assert (wide['wins'], wide['losses'], wide['ties']) == (0, 0, 2)
    assert result['S2_Deadzone_1e-4']['relative_tolerance'] == 1e-4


def test_rank_statistics_use_average_ties_and_report_unordered_pairs():
    cities = {'a': 200}
    lengths = {'A': {'a': 90}, 'B': {'a': 90}, 'C': {'a': 100}}
    result = evaluate(lengths, cities, {'A': .3, 'B': .2, 'C': .4})['S1_FullRaw']
    assert result['ranking'] == ['A', 'B', 'C']
    assert result['spearman'] == pytest.approx(3 ** .5 / 2)
    assert result['kendall_tau'] == pytest.approx(2 / (6 ** .5))
    assert result['pairwise_inversion_pct'] == 0
    assert result['comparable_pairs'] == 2
    assert result['top1_regret_pp'] == pytest.approx(.1)


def test_truth_ties_and_unmeasured_cases_are_distinguished():
    lengths = {'A': {'a': 90}, 'B': {'a': 100}}
    result = evaluate(lengths, {'a': 500}, {'A': .3, 'B': .3})['S1_FullRaw']
    assert result['spearman'] is None
    assert result['kendall_tau'] is None
    assert result['pairwise_inversion_pct'] is None
    assert result['comparable_pairs'] == 0
    assert result['top1_regret_pp'] == 0
    with pytest.raises(ValueError, match='measurement'):
        evaluate(lengths, {'a': 500, 'b': 1000}, {'A': .3, 'B': .3})
    with pytest.raises(ValueError, match='measurement'):
        evaluate({'A': {'a': None}, 'B': {'a': 100}}, {'a': 500}, {'A': .3, 'B': .3})


def test_size_bucket_boundaries():
    assert [bucket(n) for n in [50, 199, 200, 499, 500, 999, 1000]] == [0, 0, 1, 1, 2, 2, 3]
