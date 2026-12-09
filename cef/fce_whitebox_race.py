"""Fixed-board log-ratio scoring and paired racing."""

from bisect import bisect_right
from functools import lru_cache
import math
import random
from statistics import fmean, stdev

try:
    from scipy.stats import t as scipy_t
except ImportError:
    scipy_t = None


WAVE_SIZE = 16
WAVE_LIMIT = 12
REQUEST_LIMIT = 45
SCORE_TOLERANCE = 1e-12
LAYER_LABELS = ('100-177', '178-316', '317-562', '563-1000')


@lru_cache(maxsize=128)
def student_critical(df):
    if scipy_t is not None:
        return float(scipy_t.ppf(0.975, df=df))

    def integral(angle):
        # With x = sqrt(df) * tan(angle), the density is proportional to cos(angle)**(df - 1).
        sine, cosine = math.sin(angle), math.cos(angle)
        power = df - 1
        value = sine if power % 2 else angle
        for k in range(3 if power % 2 else 2, power + 1, 2):
            value = (sine * cosine ** (k - 1) + (k - 1) * value) / k
        return value

    low, high = 0.0, math.pi / 2
    target = .95 * integral(high)
    for _ in range(55):
        middle = (low + high) / 2
        if integral(middle) < target:
            low = middle
        else:
            high = middle
    return math.sqrt(df) * math.tan((low + high) / 2)


def log_ratio_pct(values, ref_values):
    if not values or values.keys() != ref_values.keys():
        raise ValueError('log-ratio scoring requires matching nonempty case sets')
    if any(not math.isfinite(x) or x <= 0 for row in (values, ref_values) for x in row.values()):
        raise ValueError('log-ratio scoring requires positive finite objectives')
    return fmean(100 * math.log(values[c] / ref_values[c]) for c in sorted(values))


def best_entry(rows):
    rows = list(rows)
    if not rows:
        return None
    low = min(row['r_bal_pct'] for row in rows)
    tied = (row for row in rows if row['r_bal_pct'] <= low + SCORE_TOLERANCE)
    return min(tied, key=lambda row: (row.get('source_lines', math.inf),
                                     row.get('ast_nodes', math.inf), row['source_id']))


def choose_delivery(parent, parent_score, vault, *, parent_complexity=None):
    incumbent = dict(source_id=parent, r_bal_pct=parent_score)
    options = list(vault)
    if parent_complexity is None:
        options = [row for row in options if row['r_bal_pct'] < parent_score - SCORE_TOLERANCE]
    else:
        incumbent.update(parent_complexity)
    return best_entry([incumbent, *options])['source_id']


class RaceBoard:
    def __init__(self, sizes, references, seed, *, layer_bounds=(178, 317, 563),
                 layer_labels=LAYER_LABELS, targets=(100, 208, 361, 600), wave_size=WAVE_SIZE):
        if (type(wave_size) is not int or wave_size < 4 or len(sizes) not in (3 * wave_size, 4 * wave_size)
                or sizes.keys() != references.keys() or any(
                    not math.isfinite(v) or v <= 0 for v in references.values())):
            raise ValueError('require a complete three- or four-wave board and positive frozen references')
        self.sizes, self.references = dict(sizes), dict(references)
        if any(type(n) is not int or n <= 0 for n in sizes.values()):
            raise ValueError('case sizes must be positive integers')
        if len(layer_bounds) != 3 or tuple(sorted(set(layer_bounds))) != tuple(layer_bounds):
            raise ValueError('require three increasing size boundaries')
        if len(layer_labels) != 4 or len(set(layer_labels)) != 4 or len(targets) != 4:
            raise ValueError('require four distinct labels and four diagnostic target sizes')
        self.layer_labels = tuple(layer_labels)
        self.layers = {cid: bisect_right(layer_bounds, n) for cid, n in sizes.items()}
        self.strata = [[cid for cid in sizes if self.layers[cid] == k] for k in range(4)]
        if min(map(len, self.strata)) < 2:
            raise ValueError('the diagnostic contract requires at least two cases per log layer')
        # Separate streams: diagnostic case membership does not change between arms or runs.
        # This also recovers the four original screening sizes on D48.
        self.diagnostic = [cid for layer, target in zip(self.strata, targets)
                           for cid in sorted(layer, key=lambda c: (abs(sizes[c] - target), c))[:2]]
        self.screening = self.diagnostic[::2]
        count = len(sizes) // wave_size
        rng = random.Random(seed)
        waves = [[] for _ in range(count)]
        extras = []
        for layer in self.strata:
            order = sorted(layer)
            rng.shuffle(order)
            size, extra = divmod(len(order), count)
            for i, wave in enumerate(waves):
                wave.extend(order[i * size:(i + 1) * size])
            extras.append(order[len(order) - extra:] if extra else [])
        for extra in extras:
            priority = list(range(count))
            rng.shuffle(priority)
            priority.sort(key=lambda i: len(waves[i]))
            for i, cid in zip(priority, extra):
                waves[i].append(cid)
        for wave in waves:
            rng.shuffle(wave)
        if any(len(wave) != wave_size for wave in waves):
            raise AssertionError('stratified wave apportionment failed')
        self.waves = waves

    def score(self, values):
        total = log_ratio_pct(values, self.references)
        scores = {label: log_ratio_pct({c: values[c] for c in members},
                                      {c: self.references[c] for c in members})
                  for label, members in zip(self.layer_labels, self.strata)}
        return dict(r_bal_pct=total, log_ratio_pct=total, per_layer_pct=scores)

    def paired(self, values, parent):
        differences = [100 * math.log(values[c] / parent[c]) for c in sorted(values)]
        count = len(differences)
        if count < 2 or {self.layers[c] for c in values} != set(range(4)):
            return dict(n=count, lower_bound_pct=None)
        mean, error = fmean(differences), stdev(differences) / math.sqrt(count)
        critical = student_critical(count - 1)
        return dict(n=count, mean_pct=mean, standard_error_pct=error,
                    lower_bound_pct=mean - critical * error, critical_t=critical)
