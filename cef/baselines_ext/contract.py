"""Candidate interface and trusted scoring."""

import ast

from cef.patch import (ExecutionPolicyError, SYSTEM_BUILTINS, _FRAME_ATTRS,
                       SAFE_DUNDER_ATTRS, check_execution_tree)
from cef.tasks import TaskAdapter


TASK = """Write a complete Python module with solve(instance, time_limit_s, seed, observer=None).
instance['distance_matrix'] is a square NumPy array. City indices start at zero.
Return a list, tuple, or one-dimensional integer array containing every city once.
The judge measures the closed tour, including the last edge back to the first city.
Minimize the total distance, respect the time limit, and use the supplied seed.
Call observer(tour) when an improved feasible tour is available, if observer is provided.
Python standard computation libraries and NumPy are allowed. SciPy, NetworkX, file access,
network access and process operations are unavailable. Return the complete module.
"""
_JUDGE = TaskAdapter('tsp')
COMPUTE_MODULES = frozenset({
    '__future__', 'abc', 'array', 'bisect', 'collections', 'contextlib', 'copy', 'dataclasses',
    'decimal', 'enum', 'fractions', 'functools', 'hashlib', 'heapq', 'itertools', 'math', 'cmath',
    'numbers', 'numpy', 'operator', 'random', 're', 'statistics', 'string', 'struct', 'time',
    'types', 'typing',
})


def check_source(source):
    tree = check_execution_tree(ast.parse(source, filename='solver.py'))
    entries = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'solve']
    expected = ['instance', 'time_limit_s', 'seed']
    if len(entries) != 1:
        raise ValueError('provide one top-level solve function')
    args = entries[0].args
    positional = [arg.arg for arg in args.args]
    keyword = [arg.arg for arg in args.kwonlyargs]
    if (args.posonlyargs or args.vararg or args.kwarg or
            (positional, keyword) not in [(expected + ['observer'], []), (expected, ['observer'])]):
        raise ValueError('required solve(instance, time_limit_s, seed, observer=None)')
    default = args.defaults + args.kw_defaults
    if len(default) != 1 or not isinstance(default[0], ast.Constant) or default[0].value is not None:
        raise ValueError('observer must default to None')
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module]
            for name in names:
                if name.split('.')[0] not in COMPUTE_MODULES:
                    raise ExecutionPolicyError(node, f'import denied: {name}')
        if isinstance(node, ast.Name) and node.id in SYSTEM_BUILTINS:
            raise ExecutionPolicyError(node, f'builtin denied: {node.id}')
        if (isinstance(node, ast.Attribute) and (node.attr in _FRAME_ATTRS
                or node.attr.startswith('__') and node.attr not in SAFE_DUNDER_ATTRS)):
            raise ExecutionPolicyError(node, f'attribute denied: {node.attr}')
    return compile(tree, 'solver.py', 'exec')


def objective(matrix, solution):
    return _JUDGE.objective({'distance_matrix': matrix}, solution)
