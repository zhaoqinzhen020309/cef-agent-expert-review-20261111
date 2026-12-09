"""The same development signals are available to all three methods."""

from statistics import fmean


def case_feedback(evaluator, rows):
    best, initial = {}, {}
    for record in evaluator.records.values():
        cid, value = record['case_id'], record['objective']
        if record['split'] == 'dev' and value is not None:
            best[cid] = min(value, best.get(cid, value))
            if record['source_id'] == evaluator.initial_id:
                initial[cid] = value
    for row in rows:
        cid, value = row['case_id'], row['objective']
        lowest = best.get(cid)
        feedback = dict(Case=cid, TourLength=value, InitialSeedTourLength=initial.get(cid),
                        BestSeenTourLength=lowest, GapToBestSeenPct=100 * (value / lowest - 1)
                        if value is not None and lowest else None,
                        StationaryImprovementScore=row['stationary_score'], TimeUsed=row['time_used'])
        if row['error']:
            feedback['Error'] = row['error']
        yield feedback


def stationary_score(rows):
    return fmean(row['stationary_score'] for row in rows)
