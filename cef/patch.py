"""Exact edits against one immutable full-program source."""
import ast
import hashlib
import traceback


_ARITHMETIC = ('add', 'sub', 'mul', 'matmul', 'truediv', 'floordiv', 'mod',
               'pow', 'lshift', 'rshift', 'and', 'xor', 'or')
SAFE_DUNDER_ATTRS = frozenset({
    '__getitem__', '__setitem__', '__delitem__', '__len__', '__iter__', '__next__',
    '__reversed__', '__contains__', '__missing__', '__lt__', '__le__', '__eq__',
    '__ne__', '__gt__', '__ge__', '__hash__', '__bool__', '__init__', '__new__',
    '__call__', '__slots__', '__copy__', '__deepcopy__', '__repr__', '__str__',
    '__format__', '__name__', '__array__', '__pos__', '__neg__', '__abs__',
    '__invert__', '__index__', '__int__', '__float__', '__complex__', '__round__',
    '__trunc__', '__floor__', '__ceil__', '__divmod__', '__rdivmod__',
} | {f'__{prefix}{op}__' for op in _ARITHMETIC for prefix in ('', 'r', 'i')})
_FRAME_ATTRS = frozenset({
    'gi_frame', 'cr_frame', 'ag_frame', 'f_globals', 'f_locals', 'f_back',
    'f_builtins', 'f_code', 'gi_code', 'cr_code', 'ag_code', 'tb_frame', 'tb_next',
})


SYSTEM_PACKAGES = frozenset({
    'os', 'sys', 'subprocess', 'socket', 'shutil', 'pathlib', 'tempfile', 'glob', 'io', 'ctypes',
    'multiprocessing', 'concurrent', 'signal', 'resource', 'fcntl', 'pty', 'mmap', 'importlib',
    'builtins', 'inspect', 'gc', 'pickle', 'shelve', 'sqlite3', 'urllib', 'http', 'ftplib',
    'ssl', 'asyncio', 'webbrowser',
})
SYSTEM_BUILTINS = frozenset({'open', 'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint'})
SYSTEM_ATTRIBUTES = frozenset({
    '__subclasses__', '__bases__', '__mro__', '__globals__', '__code__', '__builtins__',
})
SCIENTIFIC_PACKAGES = frozenset({'scipy', 'networkx'})
STAGE3_MEMORY_MB = 2048


class ExecutionPolicyError(ValueError):
    def __init__(self, node, detail):
        self.lineno = node.lineno
        super().__init__(f'line {node.lineno}:{node.col_offset + 1}: {detail}')


def check_execution_tree(tree, *, allow_scientific=False):
    denied = SYSTEM_PACKAGES if allow_scientific else SYSTEM_PACKAGES | SCIENTIFIC_PACKAGES
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module]
            for name in names:
                if not name or getattr(node, 'level', 0) or name.split('.')[0] in denied:
                    raise ExecutionPolicyError(node, f'import denied: {name}')
        elif isinstance(node, ast.Attribute) and node.attr in SYSTEM_ATTRIBUTES:
            raise ExecutionPolicyError(node, f'attribute denied: {node.attr}')
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SYSTEM_BUILTINS:
            raise ExecutionPolicyError(node, f'builtin call denied: {node.func.id}')
    return tree


def error_frames(error, *, source=None, filename=None):
    frames = []
    lines = [] if source is None else source.splitlines()
    for frame in traceback.extract_tb(error.__traceback__):
        name = frame.filename.replace('\\', '/').rsplit('/', 1)[-1]
        if filename is None or name == filename:
            body = lines[frame.lineno - 1] if lines and 0 < frame.lineno <= len(lines) else frame.line
            frames.append(dict(filename=name, lineno=frame.lineno, function=frame.name, source_line=body or ''))
    lineno = getattr(error, 'lineno', None)
    if lineno is not None and filename:
        body = lines[lineno - 1] if 0 < lineno <= len(lines) else ''
        frames.append(dict(filename=filename, lineno=lineno, function='<validation>', source_line=body))
    return frames[-3:]


class SourceAttributeError(ValueError):
    def __init__(self, node):
        self.lineno = node.lineno
        super().__init__(f'line {node.lineno}:{node.col_offset + 1}: prohibited attribute {node.attr}')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def check_source(text, require_research=False, *, stage3=None):
    tree = ast.parse(text, filename='solver.py')
    if stage3 is not None:
        check_execution_tree(tree, **stage3)
        compile(tree, 'solver.py', 'exec')
    else:
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and (node.attr in _FRAME_ATTRS or
                    node.attr.startswith('__') and node.attr not in SAFE_DUNDER_ATTRS):
                raise SourceAttributeError(node)
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'solve']
    if len(entries) != 1 or [a.arg for a in entries[0].args.args] != ['instance','time_limit_s','seed']:
        raise ValueError('required solve(instance, time_limit_s, seed) entry')
    if require_research:
        args=entries[0].args
        optional={a.arg:default for a,default in zip(args.kwonlyargs,args.kw_defaults)}
        if (args.posonlyargs or args.vararg or args.kwarg or args.defaults or
            set(optional)!={'initial_solution','observer'} or
            any(not isinstance(default,ast.Constant) or default.value is not None
                for default in optional.values())):
            raise ValueError('research entry requires keyword-only initial_solution=None, observer=None')
    return tree


def research_capable(source):
    """Whether a source explicitly implements the optional research entry."""
    try:
        check_source(source,require_research=True)
    except (SyntaxError,ValueError,TypeError):
        return False
    return True


def observer_capable(tree):
    """Recognize a voluntary progress callback without requiring a common start."""
    entry=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='solve')
    return any(arg.arg=='observer' and isinstance(default,ast.Constant) and default.value is None
               for arg,default in zip(entry.args.kwonlyargs,entry.args.kw_defaults))


def compose(parent, package):
    if digest(parent) != package['parent_hash']:
        raise ValueError('parent hash mismatch')
    edits = package['edits']
    if len(edits) not in (1,2): raise ValueError('one or two edits required')
    if not package.get('single_edit_reason' if len(edits)==1 else 'joint_reason'):
        raise ValueError('edit grouping reason required')
    spans = []
    for i,e in enumerate(edits):
        for key in ('edit_id','purpose','prediction','exact_replacements'):
            if not e.get(key): raise ValueError('missing edit '+key)
        for r in e['exact_replacements']:
            old,new = r['old'],r['new']
            if not old or parent.count(old) != 1: raise ValueError('anchor must occur exactly once')
            start=parent.index(old); end=start+len(old)
            if any(start<b and a<end for a,b,_,_ in spans): raise ValueError('overlapping edits')
            spans.append((start,end,new,i))
    result={'P':parent}
    subsets=[('PA',{0})] if len(edits)==1 else [('PA',{0}),('PB',{1}),('PAB',{0,1})]
    for label,indices in subsets:
        text=parent
        for a,b,new,i in sorted(spans,reverse=True):
            if i in indices: text=text[:a]+new+text[b:]
        # Syntax/entry validity is recorded per variant, never prune a joint
        # because either component is invalid in isolation.
        result[label]=text
    return result
