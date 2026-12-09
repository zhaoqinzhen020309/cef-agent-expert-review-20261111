"""Selection and ranking diagnostics for a completed, fixed measurement panel."""

from fractions import Fraction
from itertools import combinations, groupby
from math import isclose, isfinite, sqrt
from numbers import Real
from statistics import fmean

from .fce_rules import select_elites
from .stable_selection import relative_score


SCALES = ('<200', '200-499', '500-999', '>=1000')
RAW_TOL = 1e-12
DEADZONES = (('1e-4', 1e-4), ('5e-4', 5e-4))


def bucket(n):
    return sum(n >= lower_bound for lower_bound in (200, 500, 1000))


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value)


def _groups(panel, cities):
    groups = [[] for _ in SCALES]
    for case in panel:
        groups[bucket(cities[case])].append(case)
    return groups


def _midranks(values):
    """Smaller values have better ranks. Exact ties receive mean occupied rank."""
    ranks = {}
    position = 1
    for _, group in groupby(sorted(values, key=values.__getitem__), key=values.__getitem__):
        tied = list(group)
        ranks.update(dict.fromkeys(tied, position + (len(tied) - 1) / 2))
        position += len(tied)
    return ranks


def _rank_diagnostics(keys, truth):
    """Compute Spearman from midranks, Kendall tau-b, and strict inversions.

    The inversion denominator contains pairs ordered by both rankings. Ties
    do not count as wins or inversions; deterministic ID order is excluded
    from rank statistics and is only used to choose a single top candidate.
    """
    prediction_ranks, truth_ranks = _midranks(keys), _midranks(truth)
    center = (len(keys) + 1) / 2
    x = {sid: rank - center for sid, rank in prediction_ranks.items()}
    y = {sid: rank - center for sid, rank in truth_ranks.items()}
    variance_product = sum(v * v for v in x.values()) * sum(v * v for v in y.values())
    spearman = sum(x[sid] * y[sid] for sid in x) / sqrt(variance_product) if variance_product else None

    concordant = discordant = truth_ties = prediction_ties = 0
    for a, b in combinations(keys, 2):
        p, t = x[a] - x[b], y[a] - y[b]
        concordant += p * t > 0
        discordant += p * t < 0
        truth_ties += bool(p and not t)
        prediction_ties += bool(t and not p)
    ordered = concordant + discordant
    tau_denominator = sqrt((ordered + truth_ties) * (ordered + prediction_ties))
    return dict(spearman=spearman,
                kendall_tau=(concordant - discordant) / tau_denominator if tau_denominator else None,
                pairwise_inversion_pct=100 * discordant / ordered if ordered else None,
                inverted_pairs=discordant, comparable_pairs=ordered,
                selector_only_tied_pairs=prediction_ties, truth_only_tied_pairs=truth_ties)


def _relative_scores(lengths, baseline, groups):
    return {sid: fmean(relative_score([row[c] for c in group], [baseline[c] for c in group])
                      for group in groups)
            for sid, row in lengths.items()}


def _tournament(lengths, groups, tolerance):
    """Count solver match wins, equal weighting across the supplied groups."""
    match_wins = dict.fromkeys(lengths, 0)
    matches = []
    for a, b in combinations(lengths, 2):
        per_group = []
        wins = losses = ties = 0
        for group in groups:
            left, right = lengths[a], lengths[b]
            votes = [0 if isclose(left[c], right[c], rel_tol=tolerance)
                     else (1 if left[c] < right[c] else -1) for c in group]
            per_group.append(Fraction(sum(votes), len(group)))
            wins += votes.count(1)
            losses += votes.count(-1)
            ties += votes.count(0)
        margin = sum(per_group) / len(groups)
        if margin:
            match_wins[a if margin > 0 else b] += 1
        matches.append(dict(left=a, right=b, wins=wins, losses=losses, ties=ties, net_vote_rate=float(margin)))
    return match_wins, matches


def _result(keys, truth, groups, **details):
    ranking = sorted(keys, key=lambda sid: (keys[sid], sid))
    selected = ranking[0]
    return dict(ranking=ranking, selected=selected, selected_true_gap_pct=truth[selected],
                top1_regret_pp=truth[selected] - min(truth.values()), case_count=sum(map(len, groups)),
                scale_counts=list(map(len, groups)),
                omitted_scales=[label for label, group in zip(SCALES, groups) if not group],
                **_rank_diagnostics(keys, truth), **details)


def _archive_rule(lengths, baseline, cities, panel, truth):
    result = select_elites({sid: [row[c] for c in panel] for sid, row in lengths.items()},
                           [baseline[c] for c in panel], {})
    scores, wins = result['scores'], result['matchup_wins']
    return _result({sid: (-wins[sid], scores[sid]) for sid in lengths}, truth, _groups(panel, cities),
                   relative_tolerance=RAW_TOL, relative_score_pct=scores,
                   matchup_wins=wins, matches=result['matches'])


def evaluate_selectors(lengths, baseline, cities, full, last, truth):
    """Evaluate fixed-panel rules with TSPLIB truth used only after ranking.

    Boards must have all source measurements. Deadzones apply to pair votes;
    tournament tie-breaks still compare baseline-relative length averages.
    Scale-balanced methods treat each observed bucket as one unit of weight.
    """
    full, last = list(full), list(last)
    if not lengths or set(lengths) != set(truth) or any(not _finite(v) for v in truth.values()):
        raise ValueError('finite TSPLIB truth required for all candidate IDs')
    if (not full or not last or len(set(full)) != len(full) or len(set(last)) != len(last)
            or not set(last) <= set(full)):
        raise ValueError('distinct nonempty last panel must be a subset of the full panel')
    for row in [baseline, *lengths.values()]:
        if any(not _finite(row.get(c)) or row[c] <= 0 for c in full):
            raise ValueError('positive finite measurement required for every candidate and case')
    if any(c not in cities or type(cities[c]) is not int or cities[c] <= 0 for c in full):
        raise ValueError('positive integer city count required for every case')

    groups = _groups(full, cities)
    observed = [group for group in groups if group]
    out = {'S0_SlideLast': _archive_rule(lengths, baseline, cities, last, truth),
           'S1_FullRaw': _archive_rule(lengths, baseline, cities, full, truth)}
    balanced_scores = _relative_scores(lengths, baseline, observed)
    for options, panel, scores in (
        ([(f'S2_Deadzone_{suffix}', tolerance) for suffix, tolerance in DEADZONES],
         [full], out['S1_FullRaw']['relative_score_pct']),
        ([('S3_ScaleBalanced', RAW_TOL), *[(f'S4_ScaleBalanced_Deadzone_{suffix}', tolerance)
                                         for suffix, tolerance in DEADZONES]], observed, balanced_scores),
    ):
        for name, tolerance in options:
            wins, matches = _tournament(lengths, panel, tolerance)
            out[name] = _result({sid: (-wins[sid], scores[sid]) for sid in lengths}, truth, groups,
                                relative_tolerance=tolerance, relative_score_pct=scores,
                                matchup_wins=wins, matches=matches)

    best = {case: min(row[case] for row in lengths.values()) for case in full}
    regrets = {sid: [fmean(100 * (row[c] / best[c] - 1) for c in group) if group else None
                     for group in groups] for sid, row in lengths.items()}
    worst = {sid: max(v for v in row if v is not None) for sid, row in regrets.items()}
    out['MinimaxScaleRegret'] = _result({sid: (worst[sid], balanced_scores[sid]) for sid in lengths},
                                       truth, groups, max_scale_regret_pct=worst,
                                       scale_regret_pct=regrets, relative_score_pct=balanced_scores)

    ranks = {c: _midranks({sid: row[c] for sid, row in lengths.items()}) for c in full}
    borda = {sid: fmean(fmean(ranks[c][sid] for c in group) for group in observed) for sid in lengths}
    out['ScaleBorda'] = _result({sid: (borda[sid], balanced_scores[sid]) for sid in lengths},
                               truth, groups, scale_borda_rank=borda, relative_score_pct=balanced_scores)
    return out
