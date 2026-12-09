"""Optional leaf-line sampling and strict observation checks in a fresh worker."""

from collections import Counter
import ast
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread, get_ident

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cef import worker
from cef.fce_whitebox_sandbox import child_environment, diagnostic_process
from cef.patch import check_source, observer_capable
from cef.runner import deadline_exceeded
from cef.tasks import TaskAdapter


def _child():
    meta = json.loads(sys.stdin.readline())
    samples = Counter()
    functions = set()
    observations = dict(first_feasible=None, best_observed=None, error=None)
    adapter = TaskAdapter(meta['task'])
    if adapter.task == 'cvrp':
        # The observer is trusted, but runs under the same audit hook as the solver.
        from cef import cvrp_data
    if sys.platform.startswith('linux'):
        import resource
        limit = 1024 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    def install(code, scope):
        exec(code, scope)
        original = scope['solve']

        def solve(instance, limit, seed, **kwargs):
            positive = Event()
            ident = get_ident()

            def sample():
                while not positive.wait(meta['interval']):
                    frame = sys._current_frames().get(ident)
                    leaf = True
                    while frame is not None:
                        if frame.f_code.co_filename == 'solver.py':
                            functions.add((frame.f_code.co_name, frame.f_code.co_firstlineno))
                            if leaf:
                                if frame.f_lineno is not None and frame.f_lineno > 0:
                                    samples[frame.f_lineno] += 1
                                leaf = False
                        frame = frame.f_back

            def observe(solution=None, **event):
                if event.get('event', 'solution') != 'solution':
                    return
                try:
                    value = adapter.objective(instance, solution.tolist() if hasattr(solution, 'tolist') else solution)
                except Exception as exc:
                    observations['error'] = f'{type(exc).__name__}: {exc}'
                    raise
                first, best = observations['first_feasible'], observations['best_observed']
                if first is None:
                    observations['first_feasible'] = dict(objective=value)
                if best is None or value < best['objective']:
                    observations['best_observed'] = dict(objective=value)

            if 'observer' in kwargs:
                kwargs['observer'] = observe
            sampler = None
            if meta['sample']:
                sampler = Thread(target=sample, daemon=True)
                sampler.start()
            try:
                return original(instance, limit, seed, **kwargs)
            finally:
                positive.set()
                if sampler is not None:
                    sampler.join()

        scope['solve'] = solve

    # Reuse the normal worker's code validation, restricted imports and live protocol.
    # This interposition is process-local and used only by the diagnostic entry.
    worker.exec = install
    worker.main()
    print(json.dumps(dict(whitebox=dict(progress=observations, samples=samples, functions=sorted(functions)))), flush=True)


def measure_diagnostic(source, adapter, instance, seconds, seed, *, sample=False, timeout=None, sample_interval_s=0.002):
    base = dict(valid=False, objective=None, error=None, error_location=[], progress={},
                sample_count=0, line_samples={}, leaf_lines=[], unhit_functions=[], solver_elapsed=None)
    try:
        tree = check_source(source)
        request = dict(source=source, instance=adapter.solver_input(instance), seed=seed, limit=seconds,
                       research_request=dict(kind='progress', observer_available=observer_capable(tree)))
        task = getattr(adapter, 'adapter', adapter).task
        header = json.dumps(dict(task=task, sample=sample, interval=sample_interval_s))
        wire = header + '\n' + json.dumps(request, allow_nan=False) + '\nGO\n'
        command = [sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve())]
        with TemporaryDirectory(prefix='cef_leaf_') as scratch:
            with diagnostic_process(command, cwd=scratch, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.DEVNULL, encoding='utf-8', env=child_environment(seed)) as (process, _):
                stdout, _ = process.communicate(wire, timeout=timeout if timeout is not None else seconds + 12)
        lines = stdout.splitlines()
        if process.returncode or len(lines) < 3 or lines[0] != 'READY':
            raise ValueError('diagnostic worker failed before recording a result')
        reply, evidence = json.loads(lines[-2]), json.loads(lines[-1])['whitebox']
        base.update(error_location=reply.get('error_location', []), solver_elapsed=reply['solver_elapsed'],
                    progress=evidence['progress'])
        if sample:
            seen = {tuple(pair) for pair in evidence['functions']}
            base['unhit_functions'] = [
                dict(name=node.name, line=node.lineno) for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and
                (node.name, min([node.lineno, *(d.lineno for d in node.decorator_list)])) not in seen]
        total = sum(evidence['samples'].values())
        source_lines = source.splitlines()
        peaks = sorted(evidence['samples'].items(), key=lambda x: (-x[1], int(x[0])))[:8]
        base.update(sample_count=total, line_samples=evidence['samples'], leaf_lines=[
            dict(line=n, samples=count, share_pct=100 * count / total,
                 source=[dict(line=i, text=source_lines[i - 1])
                         for i in range(max(1, n - 2), min(n + 2, len(source_lines)) + 1)])
            for line, count in peaks for n in [int(line)]])
        if reply['error']:
            base['error'] = reply['error']
        else:
            answer = reply['answer']
            if not isinstance(answer, dict) or 'solution' not in answer:
                raise ValueError('missing solution')
            value = adapter.objective(instance, answer['solution'])
            if not math.isfinite(value) or value <= 0:
                raise ValueError('nonpositive/nonfinite objective')
            base.update(objective=value, error=evidence['progress']['error'])
            if deadline_exceeded(reply['solver_elapsed'], seconds):
                base['error'] = 'TimeoutError: candidate late return'
            base['valid'] = base['error'] is None
    except subprocess.TimeoutExpired:
        base['error'] = 'TimeoutError: diagnostic solve deadline'
    except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
        base['error'] = f'{type(exc).__name__}: {exc}'
    return base


if __name__ == '__main__':
    _child()
