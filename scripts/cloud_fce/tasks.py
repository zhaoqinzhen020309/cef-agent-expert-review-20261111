"""TSP scoring and loading for the standalone FCE release."""

import math
from numbers import Integral
from pathlib import Path

from .cloud_tsplib import load_matrix


class TaskAdapter:
    def __init__(self, task):
        if task != 'tsp':
            raise ValueError('this standalone release supports TSP')
        self.task = task

    def seed_source(self):
        return (Path(__file__).parent / 'seeds' / 'tsp.py').read_text(encoding='utf-8')

    def load(self, row, *, matrix_array=False):
        matrix = load_matrix(row)
        return dict(distance_matrix=matrix if matrix_array else matrix.tolist(), reference=row['reference'])

    def solver_input(self, instance):
        return {'distance_matrix': instance['distance_matrix']}

    def objective(self, instance, solution):
        p = instance['distance_matrix']
        n = len(p)
        if (not isinstance(solution, (list, tuple)) or len(solution) != n
                or any(isinstance(x, bool) or not isinstance(x, Integral) for x in solution)
                or sorted(solution) != list(range(n))):
            raise ValueError('solution must be a permutation of every index exactly once')
        length = sum(p[solution[i]][solution[(i + 1) % n]] for i in range(n))
        if not math.isfinite(length):
            raise ValueError('nonfinite objective')
        return float(length)

    def score(self, instance, solution):
        objective = self.objective(instance, solution)
        reference = instance['reference']
        if reference <= 0:
            raise ValueError('positive matched reference required')
        return objective, 100 * (objective / reference - 1)
