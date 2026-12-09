"""CVRP instance contracts, isolated generators and feasible reference solutions."""
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import subprocess
import sys

import numpy as np

from .config import file_hash
from .store import canonical
from .task_tools import _atomic

PROTOCOL = 'cef_cvrp_eohs256_supplement64_v1'
UNIFORM_GENERATOR = '''import numpy as np
def generate(n_cities, seed, parameters):
    rng = np.random.RandomState(seed)
    coords = rng.uniform(0., 1., (n_cities, 2))
    demands = rng.randint(1, 10, n_cities)
    demands[0] = 0
    return {"coordinates": coords.tolist(), "demands": demands.tolist(),
            "capacity": int(parameters.get("capacity", 40))}
'''


def validate_instance(instance):
    matrix = np.asarray(instance['distance_matrix'], dtype=float)
    xy = np.asarray(instance['coordinates'], dtype=float)
    demand = instance['demands']; capacity = instance['capacity']
    n = len(demand)
    if n < 2 or xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError('CVRP requires a depot and customers with finite coordinates')
    if (matrix.shape != (n, n) or not np.isfinite(matrix).all() or (matrix < 0).any()
            or not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0)
            or not np.allclose(np.diag(matrix), 0, atol=1e-10, rtol=0)):
        raise ValueError('CVRP requires a symmetric nonnegative original distance matrix')
    if (isinstance(capacity, bool) or not isinstance(capacity, Integral) or capacity <= 0
            or any(isinstance(v, bool) or not isinstance(v, Integral) for v in demand)
            or demand[0] != 0 or any(v <= 0 or v > capacity for v in demand[1:])):
        raise ValueError('CVRP demands must be positive customer integers <= capacity; depot demand is zero')
    return instance


def route_objective(instance, routes):
    if isinstance(routes, np.ndarray) and routes.ndim == 1:
        routes = routes.tolist()
    if not isinstance(routes, (list, tuple)) or not routes:
        raise ValueError('solution must be a nonempty list of customer routes')
    demand = instance['demands']; matrix = instance['distance_matrix']; seen = []
    value = 0.
    for route in routes:
        if isinstance(route, np.ndarray) and route.ndim == 1:
            route = route.tolist()
        if not isinstance(route, (list, tuple)) or not route:
            raise ValueError('each route must be nonempty and exclude depot markers')
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or not 1 <= v < len(demand) for v in route):
            raise ValueError('route customer IDs must be integers in 1..n-1')
        route = [int(v) for v in route]
        if sum(demand[v] for v in route) > instance['capacity']:
            raise ValueError('route capacity exceeded')
        seen.extend(route)
        value += matrix[0][route[0]] + sum(matrix[a][b] for a,b in zip(route,route[1:])) + matrix[route[-1]][0]
    if sorted(seen) != list(range(1, len(demand))):
        raise ValueError('each customer must occur exactly once across all routes')
    if not math.isfinite(value):raise ValueError('nonfinite route objective')
    return float(value)


def generated_instance(value, n_cities):
    if not isinstance(value, dict) or set(value) != {'coordinates', 'demands', 'capacity'}:
        raise ValueError('generate must return coordinates, demands, capacity only')
    xy = np.asarray(value['coordinates'], dtype=float)
    if (xy.shape != (n_cities, 2) or not np.isfinite(xy).all()
            or (xy < 0).any() or (xy > 1).any() or len(np.unique(xy, axis=0)) != n_cities):
        raise ValueError('generator requires distinct finite unit-square coordinates, including depot 0')
    instance = dict(value, distance_matrix=np.linalg.norm(xy[:,None]-xy[None,:], axis=2).tolist())
    return validate_instance(instance)


class GeneratorAdapter:
    def solver_input(self, instance):
        return instance

    def objective(self, instance, value):
        generated_instance(value, instance['n_cities'])
        return 0.

    def score(self, instance, value):
        return self.objective(instance, value), 0.


def generate_instance(source, parameters, n_cities, seed, seconds=5):
    from .runner import Runner
    wrapped = source + '\ndef solve(instance,time_limit_s,seed):\n    return {"solution":generate(instance["n_cities"],seed,instance["parameters"])}\n'
    result = Runner(seconds, 1024).case(wrapped, GeneratorAdapter(),
                                      dict(n_cities=n_cities, parameters=parameters), seed)
    if not result['valid']:raise ValueError('CVRP generator execution: '+str(result['error']))
    return generated_instance(result['solution'], n_cities)


def reference_for(instance, root, iterations=1000, seed=2025, seconds=10.):
    """A verified feasible upper bound; no exact-CVRP solve or optimality claim."""
    validate_instance(instance)
    identity = dict(instance=instance, backend='pyvrp-0.14.1', iterations=iterations, seed=seed, seconds=seconds)
    key = hashlib.sha256(canonical(identity).encode()).hexdigest()
    path = Path(root)/(key+'.json')
    if path.exists():
        record = json.loads(path.read_text(encoding='utf-8'))
        if record['identity'] != identity:raise ValueError('reference identity changed')
    else:
        request = dict(instance=instance, iterations=iterations, seed=seed, seconds=seconds)
        completed = subprocess.run([sys.executable, '-m', 'cef.cvrp_reference_worker'],
            input=canonical(request), text=True, encoding='utf-8', capture_output=True,
            cwd=Path(__file__).resolve().parents[1], timeout=seconds+30)
        if completed.returncode:
            raise RuntimeError('CVRP reference worker failed: '+completed.stderr[-1600:])
        record = json.loads(completed.stdout)
        record['identity'] = identity
    objective = route_objective(instance, record['solution'])
    if not math.isclose(objective, record['objective'], rel_tol=0, abs_tol=1e-9):
        raise ValueError('CVRP reference objective disagrees with returned routes')
    if not path.exists():_atomic(path, canonical(record))
    return record


def save_row(folder, identifier, instance, *, group, reference, reference_kind, **metadata):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    path = folder/(identifier+'.npz')
    arrays = dict(coordinates=np.asarray(instance['coordinates'], dtype=float),
                  distance_matrix=np.asarray(instance['distance_matrix'], dtype=float),
                  demands=np.asarray(instance['demands'], dtype=np.int64), capacity=np.int64(instance['capacity']))
    if path.exists():
        with np.load(path, allow_pickle=False) as previous:
            if any(not np.array_equal(previous[k], v) for k,v in arrays.items()):
                raise ValueError('prepared CVRP instance changed: '+identifier)
    else:np.savez_compressed(path, **arrays)
    return dict(id=identifier, path=str(path.resolve()), sha256=file_hash(path), split='train',
                training_group=group, reference=float(reference), reference_kind=reference_kind, **metadata)


def audit_rows(rows, protocol=None, *, original_count=256, supplement_count=64):
    from .tasks import TaskAdapter
    if len(rows) != original_count+(supplement_count if protocol else 0):
        raise ValueError('CVRP training panel count mismatch')
    if protocol and protocol != PROTOCOL:raise ValueError('unknown CVRP protocol')
    ids, identities = set(), set()
    adapter = TaskAdapter('cvrp')
    for index, row in enumerate(rows):
        if row.get('split') != 'train' or row['id'] in ids:raise ValueError('invalid CVRP training identity')
        ids.add(row['id'])
        if row.get('path') and file_hash(row['path']) != row['sha256']:raise ValueError('CVRP file hash changed')
        instance=adapter.load(row)
        if not math.isfinite(instance.get('reference', float('nan'))) or instance['reference'] <= 0:
            raise ValueError('positive feasible comparison cost required')
        key=canonical(adapter.solver_input(instance))
        if key in identities:raise ValueError('duplicate CVRP instances')
        identities.add(key)
        expected='original' if index < original_count else 'supplement'
        if row.get('training_group') != expected:raise ValueError('CVRP training groups or order changed')
        if expected=='supplement':
            actual=adapter.objective(instance,row['reference_solution'])
            if not math.isclose(actual,row['reference'],rel_tol=0,abs_tol=1e-9):
                raise ValueError('supplement reference does not match its feasible routes')
    return dict(valid=True, task='cvrp', original=original_count, supplement=supplement_count if protocol else 0)
