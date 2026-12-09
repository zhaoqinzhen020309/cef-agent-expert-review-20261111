"""Dynamic, development-only Stage-3 ranking and archive admission."""

import math
import re
from itertools import chain
from statistics import fmean


SCORERS = ('relative_best', 'borda', 'raw_mean')
TIE_TOL = 1e-9
BLUEPRINT_GUIDE = 'Use at most 100 English words plus Chinese characters. Describe structure only, without self-rated scores.'
BLUEPRINT_UNITS = re.compile(r"[A-Za-z]+(?:['’-][A-Za-z]+)*|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]")


def legal(value):
    return type(value) in (int, float) and math.isfinite(value)


def compare_values(left, right, direction):
    if not legal(left) or not legal(right):
        return int(legal(left)) - int(legal(right))
    if math.isclose(left, right, rel_tol=TIE_TOL, abs_tol=TIE_TOL):
        return 0
    return 1 if (left < right) == (direction == 'minimize') else -1


def borda_profiles(pool, direction='minimize'):
    if direction not in ('minimize', 'maximize'):
        raise ValueError('objective direction must be minimize or maximize')
    if not pool:
        return {}
    cases = next(iter(pool.values()))['values'].keys()
    if not cases or any(entry['values'].keys() != cases for entry in pool.values()):
        raise ValueError('Borda requires one shared, nonempty board')
    if len(pool) == 1:
        sid, entry = next(iter(pool.items()))
        return {sid: {cid: float(legal(value)) for cid, value in entry['values'].items()}}
    return {sid: {cid: (sum((1 + compare_values(value, other['values'][cid], direction)) * .5
                            for oid, other in pool.items() if oid != sid) / (len(pool) - 1)
                       if legal(value) else 0.0) for cid, value in entry['values'].items()}
            for sid, entry in pool.items()}


def relative_profiles(pool, direction, history=()):
    # Include legal pilot observations and regressed full-board submissions in the reference.
    observations = chain((item for row in pool.values() for item in row['values'].items()), history)
    cases = next(iter(pool.values()))['values']
    best = {}
    choose = min if direction == 'minimize' else max
    for cid, value in observations:
        if cid not in cases or not legal(value):
            continue
        if value < 0:
            return None
        best[cid] = choose(value, best.get(cid, value))

    def relative(cid, value):
        if not legal(value):
            return 0.0
        reference = best[cid]
        if direction == 'maximize':
            return max(0.0, value) / reference if reference else 0.0
        return reference / value if reference else 1.0 / (1.0 + value)

    return {sid: {cid: relative(cid, value) for cid, value in entry['values'].items()}
            for sid, entry in pool.items()}


def score_key(row, scorer, direction):
    if scorer == 'relative_best':
        return (-row['relative_best'],)
    if scorer == 'borda':
        return (-row['borda'], -row['legal_cases'])
    mean = row['raw_mean']
    return (-row['legal_cases'], 0 if mean is None else mean if direction == 'minimize' else -mean)


def improves(candidate, previous, scorer, direction):
    effective = candidate['effective_scorer']
    if scorer == 'raw_mean':
        return score_key(candidate, effective, direction) < score_key(previous, effective, direction)
    return candidate[scorer] > previous[scorer]


def ranking_key(row, scorer='borda', direction='minimize'):
    return (*score_key(row, scorer, direction), row['ast_nodes'], row['source_lines'], row['source_id'])


def borda_rank(pool, direction='minimize', *, scorer='borda', history=()):
    if scorer not in SCORERS:
        raise ValueError('unknown Stage-3 scorer')
    profiles = borda_profiles(pool, direction)
    relative = relative_profiles(pool, direction, history) if pool and scorer == 'relative_best' else None
    effective = 'borda' if relative is None and scorer == 'relative_best' else scorer
    ranking = []
    for sid, entry in pool.items():
        values = [v for v in entry['values'].values() if legal(v)]
        ranking.append(dict(source_id=sid, borda=fmean(profiles[sid].values()), legal_cases=len(values),
                            raw_mean=fmean(values) if values else None, ast_nodes=entry.get('ast_nodes', 0),
                            source_lines=entry.get('source_lines', 0), effective_scorer=effective))
        if scorer == 'relative_best':
            ranking[-1]['relative_best'] = fmean(relative[sid].values()) if relative is not None else ranking[-1]['borda']
    return sorted(ranking, key=lambda row: ranking_key(row, effective, direction))


def select_primary(pool, direction, *, tried=None, scorer='relative_best', history=(),
                   stagnation=None, max_stagnation=2):
    ranked = borda_rank(pool, direction, scorer=scorer, history=history)
    if not ranked:
        return None
    if stagnation is not None:
        tiers = {row['source_id']: stagnation.get(row['source_id'], 0) // max_stagnation for row in ranked}
        best_tier = min(tiers.values())
        ranked = [row for row in ranked if tiers[row['source_id']] == best_tier]
    tried = tried or {}
    top = ranked[0]

    def tied(row):
        left, right = top[scorer], row[scorer]
        if scorer == 'raw_mean' and top['legal_cases'] != row['legal_cases']:
            return False
        return left is right if left is None or right is None else math.isclose(
            left, right, rel_tol=TIE_TOL, abs_tol=TIE_TOL)

    return min((r for r in ranked if tied(r)), key=lambda r: (
        tried.get(r['source_id'], 0), r['ast_nodes'], r['source_id']))['source_id']


def grade_submission(ranking, source_id, parent, *, scorer, direction, case_count):
    measured = {r['source_id']: r for r in ranking}
    candidate = measured[source_id]
    receipt = dict(source_id=source_id, parent=parent, scorer=candidate['effective_scorer'],
                   score=candidate[scorer], legal_cases=candidate['legal_cases'])
    if parent is None:
        valid = candidate['legal_cases'] == case_count
        return dict(receipt, admitted=valid, validation='[LEGAL ROOT]' if valid else '[INVALID ROOT]')
    previous = measured[parent]
    improved = improves(candidate, previous, scorer, direction)
    current_score, old_score = candidate[scorer], previous[scorer]
    delta = None if current_score is None or old_score is None else current_score - old_score
    if delta is not None and scorer == 'raw_mean' and direction == 'minimize':
        delta = -delta
    tag = 'IMPROVED' if improved else 'REGRESSED'
    if delta == 0 and candidate['legal_cases'] == previous['legal_cases']:
        tag = 'TIED'
    suffix = '' if improved else ' - DO NOT REPEAT'
    if scorer == 'raw_mean' and candidate['legal_cases'] != previous['legal_cases']:
        detail = f" {candidate['legal_cases'] - previous['legal_cases']:+d} legal cases"
    else:
        detail = '' if delta is None else f' {delta:+.6g}'
    return dict(receipt, admitted=improved, parent_score=old_score, delta=delta,
                parent_legal_cases=previous['legal_cases'], validation=f'[{tag}{detail}{suffix}]')


def blueprint_parts(blueprint):
    fields = re.findall(r'(?:^|[.!?。；;]\s*)(Data structure|Search mechanism|数据结构|搜索机制)[:：]\s*([^.!?。；;]+)',
                        blueprint, re.IGNORECASE)
    aliases = {'数据结构': 'data structure', '搜索机制': 'search mechanism'}
    return {aliases.get(key.casefold(), key.casefold()): ' '.join(value.casefold().split()) for key, value in fields}


def validate_blueprint(blueprint):
    if not isinstance(blueprint, str) or not blueprint.strip():
        raise ValueError('Provide a nonempty design_blueprint. ' + BLUEPRINT_GUIDE)
    if any(tag in blueprint.upper() for tag in ('[VALIDATED', '[FALSIFIED', '[IMPROVED', '[REGRESSED', '[TIED', '[LEGAL ROOT', '[INVALID ROOT')):
        raise ValueError('Validation labels are host-only. ' + BLUEPRINT_GUIDE)
    units = list(BLUEPRINT_UNITS.finditer(blueprint))
    if len(units) > 100:
        blueprint = blueprint[:units[99].end()]
    return blueprint.strip()

