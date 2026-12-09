"""Causal solution-pair evidence from one frozen lineage and isomorphic inputs."""

import json
import math
import platform

import numpy as np

from .fce_measurements import coordinate_hash
from .parallel import completed_tasks
from .run_eval_calibration import coordinates, distance_matrix
from .runner import Runner
from .store import canonical, digest
from .task_tools import _atomic


PARENT_LABEL = '26_R2_4d37641b'
PARENT_HASH = '4d37641b6de77ebb469d30d8019ba7b9eea710671d13012ba816bc41c134fa22'
PREDECESSOR_LABEL = '26_R1_9956d512'
PREDECESSOR_HASH = '9956d5122b9075bc47c33d172e8a251ad09f7902dd304583049d42e1574588bb'
VARIANTS = ('parent', 'predecessor', 'relabel_1', 'relabel_2')
SOURCES = dict(parent=PARENT_HASH, predecessor=PREDECESSOR_HASH,
               relabel_1=PARENT_HASH, relabel_2=PARENT_HASH)
SECONDS = 60.0


def lineage_codes(fixtures, parent):
    if parent != PARENT_HASH:
        raise ValueError('the evidence plan is bound to the archived Round 2 parent')
    codes = {}
    for label, expected in ((PARENT_LABEL, PARENT_HASH), (PREDECESSOR_LABEL, PREDECESSOR_HASH)):
        row = fixtures['sources'][label]
        if row['sha256'] != expected or digest(row['source']) != expected:
            raise ValueError(f'causal lineage digest mismatch: {label}')
        codes[expected] = row['source']
    return codes


def input_instance(case_id, case):
    points = coordinates(case)
    if len(points) != case['n'] or coordinate_hash(points) != case_id:
        raise ValueError(f'case identity mismatch: {case_id}')
    return dict(distance_matrix=distance_matrix(points, integer=False).tolist())


def permutations(case_id, n):
    first = None
    for number in (1, 2):
        nonce = digest(f'causal-lineage-2026-r2:{case_id}:{number}')
        rng = np.random.default_rng(int(nonce[:16], 16))
        order = rng.permutation(n)
        if order[0] == 0:
            order[0], order[1] = order[1], order[0]
        if first is not None and np.array_equal(first, order):
            order[1], order[2] = order[2], order[1]
        if first is None:
            first = order
        yield order


def restore_solution(solution, order):
    # order maps a relabeled index back to the index of the original input.
    return [int(order[i]) for i in solution]


def measure(source, instance, order, adapter, seed):
    if order is None:
        shuffled = instance
    else:
        matrix = np.asarray(instance['distance_matrix'])
        shuffled = dict(instance, distance_matrix=matrix[np.ix_(order, order)].tolist())
    row = Runner(SECONDS).case(source, adapter, shuffled, seed)
    if not row['valid']:
        return dict(valid=False, error=row['error'], solver_elapsed=row['solver_elapsed'])
    solution = row['solution']
    if order is not None:
        solution = restore_solution(solution, order)
    value = adapter.objective(instance, solution)
    error = abs(value - row['objective'])
    if error >= 1e-9 or not math.isfinite(value) or value <= 0:
        raise ValueError(f'inverse relabeling changed objective: {error}')
    return dict(valid=True, solution=solution, objective=value, solver_elapsed=row['solver_elapsed'],
                raw_objective=row['objective'], mapping_error=error)


def select_witnesses(results, sizes):
    selected = []
    for case_id, measured in results.items():
        parent = measured['parent']
        if not parent['valid']:
            continue
        trapped = parent['objective']
        better = min(((measured[tag]['objective'], tag) for tag in VARIANTS[1:]
                      if measured[tag]['valid']), default=None)
        if better is None or better[0] >= trapped - 1e-9:
            continue
        cost, tag = better
        selected.append(dict(case_id=case_id, size=sizes[case_id], y_trapped=parent['solution'],
                             cost_trapped=trapped, y_better=measured[tag]['solution'], cost_better=cost,
                             gap_pct=100 * (trapped - cost) / trapped,
                             witness_source_tag={'predecessor': 'same_lineage_predecessor',
                                                 'relabel_1': 'isomorphic_relabel_1',
                                                 'relabel_2': 'isomorphic_relabel_2'}[tag]))
    return sorted(selected, key=lambda r: (-r['gap_pct'], r['case_id']))[:4]


def prepare_witnesses(root, cases, codes, adapter, workers):
    """Commit each four-way case together, so a resumed pair is still same-batch."""
    if workers < 4 or set(codes) != {PARENT_HASH, PREDECESSOR_HASH} or any(
            digest(source) != sid for sid, source in codes.items()):
        raise ValueError('the causal evidence plan requires four workers and the two frozen lineage sources')
    cases = {c: row for c, row in cases.items() if row['n'] >= 317}
    ids = sorted(cases)
    binding = dict(version=1, lineage_seed=2026, latest_round=2, seconds=SECONDS, workers=workers,
                   machine=dict(node=platform.node(), processor=platform.processor(), os=platform.system()),
                   plan={cid: dict(n=cases[cid]['n'], seed=cases[cid]['seed']) for cid in ids}, sources=SOURCES)
    freeze = root / 'freeze.json'
    if freeze.exists():
        if json.loads(freeze.read_text(encoding='utf-8')) != binding:
            raise ValueError('causal evidence cache binding changed; use an independent output directory')
    else:
        _atomic(freeze, canonical(binding))

    def result_path(cid):
        return root / 'receipts' / (cid + '.json')

    def solve(job):
        cid, tag = job
        row = cases[cid]
        instance = input_instance(cid, row)
        order = orders[cid].get(tag)
        return measure(codes[SOURCES[tag]], instance, order, adapter, row['seed'])

    results = {}
    orders = {cid: dict(zip(VARIANTS[2:], permutations(cid, cases[cid]['n']))) for cid in ids}
    width = workers // 4
    for offset in range(0, len(ids), width):
        group = ids[offset:offset + width]
        pending = []
        expected = {}
        staged = {}
        for cid in group:
            identity = dict(case_id=cid, seed=cases[cid]['seed'], seconds=SECONDS, sources=SOURCES,
                            permutation_sha256={tag: digest(canonical(order.tolist()))
                                                    for tag, order in orders[cid].items()})
            expected[cid] = identity
            path = result_path(cid)
            if path.exists():
                saved = json.loads(path.read_text(encoding='utf-8'))
                if saved['identity'] != identity or set(saved['records']) != set(VARIANTS):
                    raise ValueError(f'causal receipt identity mismatch: {cid}')
                results[cid] = saved['records']
            else:
                pending.extend((cid, tag) for tag in VARIANTS)
                staged[cid] = {}
        for (cid, tag), record in completed_tasks(pending, solve, workers):
            records = staged[cid]
            records[tag] = record
            if len(records) == len(VARIANTS):
                _atomic(result_path(cid), canonical(dict(identity=expected[cid], records=records)))
                results[cid] = records
        if pending:
            print(f'Causal evidence | {offset + len(group)}/{len(ids)} cases | '
                  f'{len(pending)} new solves', flush=True)

    selected = select_witnesses(results, {c: r['n'] for c, r in cases.items()})
    if not selected:
        raise RuntimeError('no strictly better legal causal witness was measured')
    for row in selected:
        instance = input_instance(row['case_id'], cases[row['case_id']])
        for route, cost in (('y_trapped', 'cost_trapped'), ('y_better', 'cost_better')):
            if abs(adapter.objective(instance, row[route]) - row[cost]) >= 1e-9:
                raise ValueError(f'witness solution receipt mismatch: {row["case_id"]}')
    _atomic(root / 'witnesses.json', canonical(dict(binding=binding, witnesses=selected,
        solves=len(results)*len(VARIANTS), legal=sum(r['valid'] for case in results.values() for r in case.values()))))
    return selected
