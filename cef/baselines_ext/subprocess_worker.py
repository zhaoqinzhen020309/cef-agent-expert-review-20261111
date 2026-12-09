"""Run one case under CEF's restricted candidate namespace."""

import contextlib
from importlib import import_module
import json
import os
import random
import sys
import time

THREAD_ENV = {key + '_NUM_THREADS': '1' for key in ('OMP', 'MKL', 'OPENBLAS', 'NUMEXPR')}


def main():
    os.environ.update(THREAD_ENV)
    import numpy as np
    from cef.patch import STAGE3_MEMORY_MB
    from cef.worker import stage3_namespace
    from .contract import COMPUTE_MODULES, check_source, objective

    request = json.loads(sys.stdin.readline())
    if sys.platform.startswith('linux'):
        import resource

        limits = resource.getrlimit(resource.RLIMIT_AS)
        cap = min([STAGE3_MEMORY_MB * 1024 ** 2,
                   *(limit for limit in limits if limit != resource.RLIM_INFINITY)])
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))

    random.seed(request['seed'])
    np.random.seed(request['seed'] % (2**32))
    # Preload vetted libraries while the trusted worker can still load their
    # extension modules. Candidate imports continue through the restricted hook.
    for module in sorted(COMPUTE_MODULES):
        import_module(module)
    np.linalg.norm(np.zeros(1))
    matrix = np.load(request['matrix'], allow_pickle=False)
    # Judge against a separate, trusted matrix even if a solver updates its working copy.
    instance = {'distance_matrix': matrix.copy()}
    wire = sys.stdout

    def send(**event):
        print(json.dumps(event, allow_nan=False), file=wire, flush=True)

    code = check_source(request['source'])
    send(ready=True)
    if sys.stdin.readline().strip() != 'start':
        return
    best = None
    invalid = False
    start = time.monotonic()

    def observe(solution):
        nonlocal best, invalid
        try:
            value = objective(matrix, solution)
        except ValueError:
            invalid = True
            send(invalid=True)
            raise
        if best is None or value < best:
            best = value
            send(incumbent=value, time_used=time.monotonic() - start)

    try:
        with contextlib.redirect_stdout(sys.stderr):
            namespace, _ = stage3_namespace('external_tsp_solver', allow_scientific=False)
            builtins = namespace['__builtins__']
            cef_import = builtins['__import__']

            def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
                if level or name.split('.')[0] not in COMPUTE_MODULES:
                    raise ImportError('import denied: ' + name)
                return cef_import(name, globals, locals, fromlist, level)

            builtins['__import__'] = restricted_import
            exec(code, namespace)
            tour = namespace['solve'](instance, request['limit'], request['seed'], observer=observe)
            observe(tour)
        send(objective=None if invalid else best, time_used=time.monotonic() - start,
             error='invalid observer solution' if invalid else None)
    except Exception as exc:
        send(objective=None, time_used=time.monotonic() - start,
             error=f'{type(exc).__name__}: {str(exc)[:600]}')


if __name__ == '__main__':
    main()
