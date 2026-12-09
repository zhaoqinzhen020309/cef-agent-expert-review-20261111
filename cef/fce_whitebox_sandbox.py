"""Small diagnostic-script capability boundary with a timed JSON-only pipe."""

import ast
import builtins
import copy
from collections.abc import Mapping
from contextlib import contextmanager
from importlib import import_module
import json
import marshal
import math
import os
from pathlib import Path
import subprocess
import struct
import sys
from tempfile import TemporaryDirectory
from threading import Timer
import time
from types import ModuleType, SimpleNamespace

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cef.process_cpu import close_process_stdin, kill_process, stop_process
from cef.patch import STAGE3_MEMORY_MB, check_execution_tree, check_source, error_frames


SAFE_NAMES = ('abs', 'all', 'any', 'bool', 'dict', 'enumerate', 'float', 'int', 'len',
              'isinstance', 'list', 'max', 'min', 'range', 'repr', 'reversed', 'round', 'set', 'sorted',
              'str', 'sum', 'tuple', 'zip', 'ArithmeticError', 'AssertionError',
              'Exception', 'IndexError', 'KeyError', 'TypeError', 'ValueError', 'ZeroDivisionError')
COMPUTE_MODULES = frozenset(('math', 'random', 'time', 'collections', 'heapq',
                             'bisect', 'itertools', 'statistics', 'functools', 'copy', 'array'))
UNSAFE_ATTRIBUTES = frozenset(('gi_frame', 'cr_frame', 'ag_frame', 'f_back', 'f_locals',
                               'f_globals', 'f_builtins', 'f_code', 'tb_frame', 'tb_next',
                               'gi_code', 'cr_code', 'ag_code', 'format', 'format_map'))
UNSAFE_EXPORTS = frozenset(('clock_settime', 'clock_settime_ns', 'tzset'))
EXTERNAL = frozenset(('open', 'os', 'sys', 'pathlib', 'subprocess', 'socket', 'ctypes',
                      'inspect', 'getattr', 'setattr', 'globals', 'locals', 'vars', 'eval',
                      'exec', 'compile', 'input', 'breakpoint', 'object'))
MAX_RESPONSE_BYTES = 128 * 1024 * 1024
MICRO_LIMIT_S = 3.0
SCRIPT_LIMIT_S = 10.0


def denied_import(node):
    return (isinstance(node, ast.Import) and any(a.name not in COMPUTE_MODULES for a in node.names)
            or isinstance(node, ast.ImportFrom) and (node.level or node.module not in COMPUTE_MODULES
                or any(a.name.startswith('_') or a.name == '*' or a.name in UNSAFE_EXPORTS for a in node.names)))


def check_script(script, *, allow_witnesses=False, stage3=None):
    if not isinstance(script, str) or not script.strip() or len(script) > 24000:
        raise ValueError('diagnostic script must contain 1–24000 characters')
    if stage3 is not None:
        tree = check_execution_tree(ast.parse(script, filename='diagnostic.py'), **stage3)
        compile(tree, 'diagnostic.py', 'exec')
        return tree
    try:
        tree = ast.parse(script, filename='diagnostic.py')
    except SyntaxError as exc:
        raise ValueError(f'line {exc.lineno}: {exc.msg}') from exc
    allowed_type_calls = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)
                          and isinstance(node.func, ast.Name) and node.func.id == 'type'
                          and len(node.args) == 1 and not isinstance(node.args[0], ast.Starred)
                          and not node.keywords}
    for node in ast.walk(tree):
        bad = (isinstance(node, (ast.ClassDef, ast.Global, ast.Nonlocal))
               or denied_import(node)
               or isinstance(node, ast.Attribute) and
                   (node.attr.startswith('__') or node.attr in UNSAFE_ATTRIBUTES)
               or isinstance(node, ast.Name) and (node.id.startswith('__') or node.id in EXTERNAL
                   or node.id == 'type' and node not in allowed_type_calls
                   or node.id == 'get_counterexample_witnesses' and not allow_witnesses))
        if bad:
            raise ValueError(f'line {node.lineno}: denied diagnostic operation {getattr(node, "attr", getattr(node, "id", type(node).__name__))}')
    return tree


def child_environment(seed=None):
    # OS loader essentials only. API credentials and user Python configuration stay in the controller.
    names = {'SYSTEMROOT', 'WINDIR', 'COMSPEC', 'PATH', 'LD_LIBRARY_PATH'}
    env = {k: v for k, v in os.environ.items() if k.upper() in names}
    return dict(env, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                NUMEXPR_NUM_THREADS='1', **({'PYTHONHASHSEED': str(seed)} if seed is not None else {}))


@contextmanager
def diagnostic_process(command, *, receipt=None, process_tree=False, **kwargs):
    # Wait for the parent to send the script/source until the memory cap is active.
    process_group = process_tree and os.name == 'posix'
    with subprocess.Popen(command, start_new_session=process_group, **kwargs) as process:
        if receipt is not None:
            receipt['started'] = True
        job = None
        try:
            if sys.platform == 'win32':
                from agent_ahd.core.windows_job import WindowsJob
                job = WindowsJob.create(memory_mb=1024)
                job.assign_pid(process.pid)
            def terminate():
                if process_tree and job is not None:
                    job.terminate_and_wait(timeout_sec=2)
                else:
                    kill_process(process, metered=receipt is not None, process_group=process_group)
            yield process, terminate
        finally:
            try:
                if process_group:
                    kill_process(process, process_group=True)
                if receipt is not None:
                    stop_process(process, receipt=receipt)
                elif process.poll() is None:
                    process.kill()
                    process.wait()
            finally:
                try:
                    if job is not None:
                        job.close()
                finally:
                    close_process_stdin(process)


def _compute_modules():
    modules = {}
    for name in COMPUTE_MODULES:
        module = import_module(name)
        exports = getattr(module, '__all__', dir(module))
        modules[name] = SimpleNamespace(**{
            key: getattr(module, key) for key in exports
            if not key.startswith('_') and key not in UNSAFE_EXPORTS
        })
    return modules


def _child():
    incoming = sys.stdin.buffer
    request = json.loads(incoming.readline())
    stage3 = request.get('stage3')
    encoder = None
    if stage3 is not None:
        # Preload the worker's NumPy dependency before setting the address-space limit.
        from cef.worker import encode_numpy as encoder, stage3_namespace
    if sys.platform.startswith('linux'):
        import resource

        memory = (STAGE3_MEMORY_MB if stage3 is not None else 768) * 1024 * 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        memory = min([memory, *(limit for limit in (soft, hard) if limit != resource.RLIM_INFINITY)])
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    allow_witnesses = request['allow_witnesses']
    allow_dev = request.get('allow_dev', False)
    tree = check_script(request['script'], allow_witnesses=allow_witnesses, stage3=stage3)
    output, used, truncated = [], 0, False
    trusted_cases = None
    trusted_witnesses = None

    def rpc(op, *args):
        print(json.dumps(dict(op=op, args=args), default=encoder), flush=True)
        header = incoming.read(8)
        if len(header) != 8:
            raise RuntimeError('diagnostic controller disconnected')
        size = struct.unpack('!Q', header)[0]
        if size > MAX_RESPONSE_BYTES:
            raise ValueError('oversized diagnostic response')
        raw = incoming.read(size)
        if len(raw) != size:
            raise RuntimeError('truncated diagnostic controller response')
        # Only the trusted parent encodes these primitive data. Messages in the
        # opposite direction remain bounded JSON and never use marshal.
        response = marshal.loads(raw)
        if 'error' in response:
            raise ValueError(response['error'])
        return response['value']

    def get_diag_cases():
        nonlocal trusted_cases
        if trusted_cases is None:
            trusted_cases = rpc('cases')
            for row in trusted_cases:
                row['instance']['diagnostic_id'] = row['id']
        return copy.deepcopy(trusted_cases)

    def get_counterexample_witnesses():
        nonlocal trusted_witnesses
        if trusted_witnesses is None:
            trusted_witnesses = rpc('witnesses')
        return copy.deepcopy(trusted_witnesses)

    current_case = [None, None]

    class DevInstance(Mapping):
        """A development input copied on access, so 64 dense inputs need not coexist in RAM."""

        def __init__(self, cid, snapshot=None):
            self._id, self._snapshot = cid, snapshot

        def _input(self):
            if self._snapshot is not None:
                return self._snapshot
            if current_case[0] != self._id:
                current_case[:] = [self._id, rpc('case', self._id)]
            return current_case[1]

        def __getitem__(self, key):
            return self._input()[key]

        def __iter__(self):
            return iter(self._input())

        def __len__(self):
            return len(self._input())

        def __deepcopy__(self, memo):
            return DevInstance(self._id, copy.deepcopy(self._input(), memo))

    def dev_id(instance):
        if type(instance) is not DevInstance or instance._id not in dev_ids:
            raise ValueError('expected an instance from DEV_CASES')
        return instance._id

    def evaluate_case(instance, solution):
        return rpc('evaluate', dev_id(instance), solution)

    def profile_run(source_id, instance, time_limit_s=2.0, seed=2025):
        if allow_dev:
            if type(time_limit_s) not in (int, float) or not 0 < time_limit_s <= MICRO_LIMIT_S:
                raise ValueError('profile_run requires 0 < time_limit_s <= 3 seconds')
            return rpc('profile', source_id, dev_id(instance), time_limit_s, seed)
        cid = instance.get('diagnostic_id') if type(instance) is dict else None
        if (not isinstance(source_id, str) or len(source_id) > 64
                or not any(row['id'] == cid and row['instance'] == instance for row in trusted_cases or ())):
            raise ValueError('profile_run accepts only an unchanged diagnostic instance and a source ID')
        if (type(time_limit_s) not in (int, float) or not math.isfinite(time_limit_s)
                or not 0 < time_limit_s <= 4 or type(seed) is not int or not 0 <= seed < 2**32):
            raise ValueError('profile_run requires 0 < time_limit_s <= 4 and a 32-bit unsigned seed')
        return rpc('profile', source_id, cid, time_limit_s, seed)

    def load_solver(source_id):
        if not isinstance(source_id, str) or len(source_id) > 64:
            raise ValueError('load_solver requires an allowed source ID')
        return rpc('source', source_id)

    def display(*args, sep=' ', end='\n'):
        nonlocal used, truncated
        if used >= 8192:
            truncated = True
            return
        text = sep.join(map(str, args)) + end
        output.append(text[:8192 - used])
        truncated |= used + len(text) > 8192
        used += len(output[-1])

    code = compile(tree, 'diagnostic.py', 'exec')

    def audit(event, args):
        if event in ('open', 'import', 'sys._current_frames', 'sys._getframe') or event.startswith((
                'os.', 'socket.', 'subprocess.', 'ctypes.', 'inspect.', 'winreg.', 'shutil.')):
            raise PermissionError('diagnostic capability denied: ' + event)

    modules = _compute_modules() if stage3 is None else {}

    def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level or name not in modules:
            raise ImportError('diagnostic import denied')
        return modules[name]

    def inspect_type(value):
        kind = type(value)
        if kind is type:
            raise TypeError('metaclass access is not a diagnostic operation')
        return kind

    def load_solver_module(source_id):
        source = load_solver(source_id)
        tree = check_source(source, stage3=stage3)
        if stage3 is not None:
            name = 'diagnostic_solver_' + source_id
            solver_scope(name)['__builtins__']['print'] = display
            module = sys.modules[name]
        else:
            module = ModuleType('diagnostic_solver')
            for node in ast.walk(tree):
                if (denied_import(node)
                        or isinstance(node, ast.Attribute) and node.attr in UNSAFE_ATTRIBUTES
                        or isinstance(node, ast.Name) and node.id == '__builtins__'):
                    raise ValueError(f'line {node.lineno}: solver module requires sandbox-safe computation')
            solver_builtins = {name: value for name, value in vars(builtins).items()
                               if not name.startswith('_') and name not in EXTERNAL
                               and name not in ('dir', 'delattr', 'help', 'credits', 'license', 'copyright', 'exit', 'quit')}
            solver_builtins.update(__import__=restricted_import, __build_class__=builtins.__build_class__,
                                   type=inspect_type, object=object, print=display)
            module.__dict__['__builtins__'] = solver_builtins
        exec(compile(tree, 'diagnostic_solver.py', 'exec'), module.__dict__)
        solve = module.solve

        def micro_solve(instance, time_limit_s, seed, **kwargs):
            if type(time_limit_s) not in (int, float) or not 0 < time_limit_s <= MICRO_LIMIT_S:
                raise ValueError('sandbox solve requires 0 < time_limit_s <= 3 seconds')
            if type(instance) is DevInstance:
                instance = copy.deepcopy(instance._input())
            return solve(instance, time_limit_s, seed, **kwargs)

        module.solve = micro_solve
        return module

    if stage3 is not None:
        namespace, solver_scope = stage3_namespace('diagnostic', **stage3)
        scope = namespace['__builtins__']
        scope.update(load_solver=load_solver, profile_run=profile_run, print=display)
    else:
        sys.addaudithook(audit)
        scope = {name: getattr(builtins, name) for name in SAFE_NAMES}
        scope.update(load_solver=load_solver, get_diag_cases=get_diag_cases, profile_run=profile_run, print=display,
                     type=inspect_type, __import__=restricted_import)
        namespace = {'__builtins__': scope}
    if allow_witnesses:
        scope['get_counterexample_witnesses'] = get_counterexample_witnesses
    if allow_dev:
        dev_ids = rpc('case_ids')
        scope.update(DEV_CASES=[dict(id=cid, instance=DevInstance(cid)) for cid in dev_ids],
                     evaluate_case=evaluate_case, load_solver_module=load_solver_module)
    error = None
    stack = []
    try:
        exec(code, namespace)
    except BaseException as exc:
        row = exc.__traceback__
        line = None
        while row:
            if row.tb_frame.f_code.co_filename == 'diagnostic.py':
                line = row.tb_lineno
            row = row.tb_next
        error = f'line {line}: {type(exc).__name__}: {exc}'
        if stage3 is not None:
            stack = error_frames(exc, source=request['script'], filename='diagnostic.py')
            stack += error_frames(exc, filename='diagnostic_solver.py')
            stack = stack[-3:]
        else:
            error = error[:1500]
    text = ''.join(output)
    print(json.dumps(dict(result=dict(pages=[text[i:i + 2048] for i in range(0, len(text), 2048)],
                                      truncated=truncated, error=error,
                                      **({'stack': stack} if stage3 is not None else {})))), flush=True)


def run_script(script, timeout_s, dispatch, *, allow_witnesses=False, allow_dev=False, max_timeout_s=SCRIPT_LIMIT_S,
               cpu_receipt=None, stage3=None):
    check_script(script, allow_witnesses=allow_witnesses, stage3=stage3)
    if type(timeout_s) not in (int, float) or not 0 < timeout_s <= max_timeout_s:
        raise ValueError(f'diagnostic timeout must be in (0, {max_timeout_s}] seconds')
    until = time.monotonic() + timeout_s
    with TemporaryDirectory(prefix='cef_whitebox_') as scratch:
        command = [sys.executable, '-I', '-B', '-u', str(Path(__file__).resolve())]
        with diagnostic_process(command, cwd=scratch, env=child_environment(), stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, receipt=cpu_receipt,
                                process_tree=stage3 is not None) as (process, terminate):
            watchdog = Timer(timeout_s, terminate)
            watchdog.start()
            try:
                process.stdin.write(json.dumps(dict(script=script, allow_witnesses=allow_witnesses,
                                                    allow_dev=allow_dev, stage3=stage3)).encode() + b'\n')
                process.stdin.flush()
                while line := process.stdout.readline(50000):
                    message = json.loads(line)
                    if 'result' in message:
                        return message['result']
                    try:
                        remaining = until - time.monotonic()
                        if remaining <= 0:
                            break
                        value = dispatch(message['op'], message['args'], remaining)
                        response = dict(value=value)
                    except (ValueError, KeyError, TypeError) as exc:
                        response = dict(error=str(exc))
                    raw = marshal.dumps(response)
                    if len(raw) > MAX_RESPONSE_BYTES:
                        raw = marshal.dumps(dict(error='oversized diagnostic response'))
                    process.stdin.write(struct.pack('!Q', len(raw)))
                    process.stdin.write(raw)
                    process.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            finally:
                watchdog.cancel()
                watchdog.join()
    return dict(pages=[], truncated=False, error=('diagnostic timeout' if time.monotonic() >= until
                                                else 'diagnostic process exited without a result'))


if __name__ == '__main__':
    _child()
