"""Validate live solver evidence and keep its interpretation separate from fitness."""
from collections import Counter
import json
import math


PROTOCOL = 'solver_progress_v1'
DEFAULT_FRACTIONS = (0.025, 0.1, 0.25, 0.75)


def parse_progress(stdout, adapter, instance, limit, request):
    """Read complete worker frames, including those written before a kill."""
    if not isinstance(stdout, str):
        stdout = (stdout or b'').decode('utf-8', errors='replace')
    first = best = result = None
    phases, opened, verified = [], [], []
    truncated, rejected = False, 0
    last_elapsed = -1
    common_start_verified = False
    first_solution = best_solution = None
    samples = Counter()
    interval = request.get('sample_interval_s')
    minimize = request.get('objective_direction', 'minimize') == 'minimize'
    for line in stdout.splitlines(keepends=True):
        if not line.endswith('\n'):
            continue
        try:
            event = json.loads(line)
        except (ValueError,RecursionError):
            rejected += 1
            continue
        if not isinstance(event, dict):
            rejected += 1
            continue
        if event.get('frame') == 'result':
            if len(line) > 2_000_000:
                raise ValueError('oversized worker result')
            result = event
            continue
        if interval is not None and event.get('frame') == 'leaf_samples':
            samples.update(event['counts'])
            continue
        if event.get('frame') != 'progress':
            rejected += 1
            continue
        kind = event.get('event')
        if kind == 'truncated':
            truncated = True
            continue
        stage = event.get('stage')
        if kind not in ('solution','phase_start','phase_end') or (
                kind!='solution' and (type(stage) is not str or not 1<=len(stage)<=64)):
            rejected += 1
            continue
        elapsed = event.get('elapsed_s')
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or not 0 <= elapsed <= limit or elapsed < last_elapsed:
            rejected += 1
            continue
        last_elapsed = elapsed
        observation = dict(elapsed_s=elapsed)
        solution = event.get('solution')
        if solution is not None:
            try:
                value = adapter.objective(instance, solution)
                if not math.isfinite(value):
                    raise ValueError('nonfinite solution objective')
            except (ValueError, TypeError, IndexError, OverflowError):
                rejected += 1
                continue
            observation.update(objective=value)
            if first is None:
                first = observation
                first_solution = solution
                common_start_verified = 'initial_solution' in request and solution == request['initial_solution']
            if best is None or (value < best['objective'] if minimize else value > best['objective']):
                best = observation
                best_solution = solution
                verified.append(observation)
        if kind in ('phase_start','phase_end'):
            observation = dict(observation, event=kind, stage=stage)
            stop=event.get('planned_stop_s')
            if type(stop) in (float,int) and math.isfinite(stop):
                observation['planned_stop_s'] = stop
            if type(event.get('iterations')) is int and event['iterations'] >= 0:
                observation['iterations'] = event['iterations']
            phases.append(observation)
            if kind == 'phase_start':
                opened.append(observation)
            else:
                index = next((i for i in reversed(range(len(opened))) if opened[i]['stage'] == observation['stage']), None)
                if index is not None:
                    opened.pop(index)
    fractions = request.get('trace_policy', {}).get('fractions', DEFAULT_FRACTIONS)
    checkpoints = []
    for fraction in (*fractions, 1.0):
        at = fraction * limit
        last = next((v for v in reversed(verified) if v['elapsed_s'] <= at), None)
        checkpoints.append(dict(at_s=at, objective=last['objective'] if last else None))
    trace = [dict(first, solution=first_solution)] if first else []
    if best is not first:
        trace.append(dict(best, solution=best_solution))
    metadata = {}
    if request.get('compact_incumbent_trace') and result is not None:
        metadata['observer_stats'] = result.get('observer_stats', {})
    if request.get('strict_observer') and result is not None:
        metadata['observer_error'] = result.get('observer_error')
    if interval is not None:
        metadata.update(leaf_samples=dict(samples), sample_interval_s=interval)
    return result, trace, dict(protocol=PROTOCOL, **metadata, coverage='observer_unavailable' if not request['observer_available']
                        else 'observed' if first else 'no_feasible_observed',
                        first_feasible=first, best_observed=best, checkpoints=checkpoints,
                        phases=phases, open_phases=opened, truncated=truncated, rejected_events=rejected,
                        initial_solution_verified=common_start_verified)
