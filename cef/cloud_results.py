"""Read and compare TSPLIB60 summaries using only the standard library."""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
METRIC = 'tsplib_original_distance_v1'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def historical_rulers():
    try:
        from .cloud_rulers import RULERS_JSON
    except ModuleNotFoundError as error:
        if error.name != f'{__package__}.cloud_rulers':
            raise
        return load(ROOT / 'benchmarks' / 'historical_tsplib60_rulers.json')
    return json.loads(RULERS_JSON)


def signed_rank(differences):
    observations = sorted((abs(x), x > 0) for x in differences if x)
    ranks = []
    i = 0
    while i < len(observations):
        j = i + 1
        while j < len(observations) and observations[j][0] == observations[i][0]:
            j += 1
        ranks.extend((i + 1 + j, positive) for _, positive in observations[i:j])
        i = j
    positive = sum(rank for rank, sign in ranks if sign)
    low = min(positive, sum(rank for rank, _ in ranks) - positive)
    counts = Counter({0: 1})
    for rank, _ in ranks:
        counts += Counter({value + rank: count for value, count in counts.items()})
    tail = sum(count for value, count in counts.items() if value <= low)
    return low / 2, min(1, Fraction(2 * tail, 2 ** len(ranks)))


def read_cases(path):
    result = load(path)
    if 'comparison' in result:
        source = result['comparison'][-1]['champion']
        path = path.parent / 'by_source' / source / 'summary.json'
        result = load(path)
    rows = result['cases']
    by_id = {row['instance_id']: row for row in rows}
    if (result['evaluation_metric'] != METRIC or len(rows) != 60 or len(by_id) != 60
            or not result['valid'] or any(not row['valid'] or row['seed'] != 2025
                                          or row['objective'] != int(row['objective'])
                                          or row['reference'] != int(row['reference'])
                                          or row['reference'] <= 0 for row in rows)):
        raise ValueError('a complete valid original-distance TSPLIB60 result at seed 2025 is required')
    if load(path.parent / 'freeze.json')['seconds'] != 60:
        raise ValueError('TSPLIB60 comparison requires 60 seconds per case')
    return by_id


def compare_rulers(runs, rulers):
    """One signed-rank observation per case, averaging seed objectives within case."""
    tables = {}
    for label, ruler in rulers['rulers'].items():
        if any(actual.keys() != ruler['cases'].keys() for actual in runs):
            raise ValueError(f'{label}: TSPLIB60 case IDs differ')
        differences = []
        for case, old in ruler['cases'].items():
            rows = [actual[case] for actual in runs]
            if any(row['reference'] != old['reference'] for row in rows):
                raise ValueError(f'{case}: published reference differs from the historical ruler')
            total = sum(int(row['objective']) - old['objective'] for row in rows)
            differences.append(Fraction(100 * total, old['reference'] * len(rows)))
        w, p = signed_rank(differences)
        wins, losses = sum(d < 0 for d in differences), sum(d > 0 for d in differences)
        tables[label] = dict(wins=wins, losses=losses, ties=len(differences) - wins - losses,
                             median_pp=float(statistics.median(differences)), mean_pp=float(statistics.mean(differences)),
                             w=w, p=float(p), p_exact=str(p))
    return tables


def print_comparisons(table):
    print('标尺 | 胜/负/平 | 中位差(pp) | 均值差(pp) | W | 双侧精确p', flush=True)
    for name, row in table.items():
        print(f'{name} | {row["wins"]}/{row["losses"]}/{row["ties"]} | {row["median_pp"]:+.6f} | '
              f'{row["mean_pp"]:+.6f} | {row["w"]:g} | {row["p"]:.9g}', flush=True)
