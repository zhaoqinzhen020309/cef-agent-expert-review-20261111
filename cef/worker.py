"""Fresh restricted worker. Defense in depth, NOT a hostile-code OS sandbox."""
import ast,builtins,collections,contextlib,functools,heapq,itertools,json,math,os,random,sys,time,traceback
import numpy as np
from numbers import Integral
from threading import Event, Thread, get_ident

if __package__:
    from .patch import (SCIENTIFIC_PACKAGES, STAGE3_MEMORY_MB, SYSTEM_ATTRIBUTES, SYSTEM_BUILTINS, SYSTEM_PACKAGES,
                        SourceAttributeError, check_source, error_frames)
else:
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from patch import (SCIENTIFIC_PACKAGES, STAGE3_MEMORY_MB, SYSTEM_ATTRIBUTES, SYSTEM_BUILTINS, SYSTEM_PACKAGES,
                        SourceAttributeError, check_source, error_frames)
    finally:
        sys.path.pop(0)

SAFE_MODULES={'math':math,'random':random,'time':time,'itertools':itertools,'functools':functools,'collections':collections,'heapq':heapq,'numpy':np}


def encode_numpy(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer) and not isinstance(value, np.bool_):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return None


def stage3_namespace(name, *, allow_scientific=False):
    from types import ModuleType, SimpleNamespace

    loading = 0
    scientific = SCIENTIFIC_PACKAGES if allow_scientific else frozenset()
    prefixes = tuple(os.path.normcase(os.path.realpath(prefix)) + os.sep
                     for prefix in {sys.prefix, sys.base_prefix})
    library_roots = tuple(os.path.normcase(os.path.realpath(path)) for path in sys.path
                          if path and os.path.normcase(os.path.realpath(path)).startswith(prefixes))

    def trusted_path(path):
        if not isinstance(path, (str, bytes)):
            return False
        target = os.path.normcase(os.path.abspath(os.fsdecode(path)))
        return any(target == root or target.startswith(root + os.sep) for root in library_roots)

    def audit(event, args):
        if event == 'open':
            if loading and trusted_path(args[0]) and not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                return
        elif event == 'import':
            if loading:
                return
        elif event in ('os.listdir', 'os.scandir') and loading and trusted_path(args[0]):
            return
        elif not event.startswith(('os.', 'socket.', 'subprocess.', 'ctypes.', 'winreg.', 'shutil.')):
            return
        raise PermissionError('candidate capability denied: ' + event)

    def imported(module, globals=None, locals=None, fromlist=(), level=0):
        nonlocal loading
        top = module.split('.')[0]
        if (level or top in SYSTEM_PACKAGES or top in {'posix', 'nt', 'posixpath', 'ntpath'}
                or top.startswith('_') and top != '__future__'
                or top not in sys.stdlib_module_names | {'numpy'} | scientific):
            raise ImportError('import denied: ' + module)
        loading += 1
        try:
            allowed = builtins.__import__(module, globals, locals, fromlist, level)
        finally:
            loading -= 1
        if top == 'time':
            return SimpleNamespace(**{key: value for key, value in vars(allowed).items()
                                      if key not in ('clock_settime', 'clock_settime_ns', 'tzset')})
        return allowed

    def guard(access):
        def guarded(obj, attribute, *args):
            if attribute in SYSTEM_ATTRIBUTES:
                raise AttributeError('attribute denied: ' + attribute)
            return access(obj, attribute, *args)
        return guarded

    def new_scope(module_name):
        allowed = {key: value for key, value in vars(builtins).items() if key not in SYSTEM_BUILTINS}
        allowed['__import__'] = imported
        for key in ('getattr', 'setattr', 'delattr', 'hasattr'):
            allowed[key] = guard(allowed[key])
        module = ModuleType(module_name)
        module.__dict__['__builtins__'] = allowed
        sys.modules[module_name] = module
        return module.__dict__

    sys.addaudithook(audit)
    return new_scope(name), new_scope


def sample_lines(stream, done, thread_id, interval):
    counts = collections.Counter()
    next_flush = time.monotonic() + 1
    while not done.wait(interval):
        frame = sys._current_frames().get(thread_id)
        while frame is not None:
            if frame.f_code.co_filename == 'solver.py':
                if frame.f_lineno:
                    counts[frame.f_lineno] += 1
                break
            frame = frame.f_back
        if time.monotonic() >= next_flush:
            stream.write(json.dumps(dict(frame='leaf_samples', counts=counts)) + '\n')
            stream.flush()
            counts.clear()
            next_flush = time.monotonic() + 1
    if counts:
        stream.write(json.dumps(dict(frame='leaf_samples', counts=counts)) + '\n')
        stream.flush()


def main():
    request=json.loads(sys.stdin.readline())
    sys.stdout.write('READY\n'); sys.stdout.flush()
    if sys.stdin.readline().strip()!='GO': return
    start=time.monotonic(); cpu_start=time.process_time(); error_location=[]
    timing=open('worker_timing.jsonl','w',encoding='utf-8',buffering=1)

    def mark(name, value=None):
        timing.write(json.dumps([name,time.perf_counter_ns() if value is None else value])+'\n')

    solver_start=solver_elapsed=None
    research=request.get('research_request'); trace=[]; observation_error=None
    progress=bool(research and research['kind']=='progress')
    stream=sys.stdout
    counts={'solution':0,'phase':0}
    last_solution=None
    compact = progress and research.get('compact_incumbent_trace', False)
    strict = progress and research.get('strict_observer', False)
    stage3 = request.get('stage3_sandbox')
    direction = research.get('objective_direction', 'minimize') if progress else 'minimize'
    interval = research.get('sample_interval_s') if progress else None
    if (strict or stage3 is not None) and sys.platform.startswith('linux'):
        import resource
        memory = request.get('memory_mb', STAGE3_MEMORY_MB) * 1024 * 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        memory = min([memory, *(limit for limit in (soft, hard) if limit != resource.RLIM_INFINITY)])
        resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    if compact:
        if not __package__:
            from pathlib import Path
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        instance = request['instance']
        task = 'fssp' if 'processing_times' in instance else 'cvrp' if 'demands' in instance else 'tsp'
        if task != 'tsp':
            from cef.tasks import TaskAdapter
            if task == 'cvrp':
                # Load the validator before installing the solver's filesystem audit hook.
                from cef import cvrp_data
            adapter = TaskAdapter(task)
    slots = {}
    best_objective = math.inf if direction == 'minimize' else -math.inf
    incumbent_improvements = 0

    def report(solution=None, *, event='solution', stage=None, planned_stop_s=None, iterations=None):
        nonlocal last_solution, best_objective, incumbent_improvements, observation_error
        if type(event) is not str or event not in ('solution','phase_start','phase_end'):
            return
        elapsed=time.monotonic()-solver_start
        category='solution' if event=='solution' else 'phase'
        limit=64 if category=='solution' else 32
        if compact and event == 'solution':
            try:
                if task == 'tsp':
                    matrix = instance['distance_matrix']
                    n = len(matrix)
                    route = [int(city) for city in solution]
                    if (len(route) != n or any(not isinstance(city, Integral) or isinstance(city, (bool, np.bool_))
                                               for city in solution) or len(set(route)) != n
                            or min(route) != 0 or max(route) != n - 1):
                        raise ValueError('solution must be a permutation of every index exactly once')
                    objective = sum(matrix[a][b] for a, b in zip(route, route[1:] + route[:1]))
                else:
                    route = json.loads(json.dumps(solution, default=encode_numpy, allow_nan=False))
                    objective = adapter.objective(instance, route)
                if (objective < best_objective if direction == 'minimize' else objective > best_objective):
                    best_objective = objective
                    incumbent_improvements += 1
                    frame = dict(frame='progress', event='solution', elapsed_s=elapsed, solution=route)
                    slots.setdefault('first', frame)
                    for bound in (*research['trace_policy']['fractions'], 1.0):
                        if elapsed <= bound * request['limit']:
                            slots[bound] = frame
            except (TypeError, ValueError, OverflowError) as error:
                if strict and observation_error is None:
                    observation_error = f'invalid observer solution: {type(error).__name__}: {error}'
            return
        if counts[category]>limit:
            return
        if event!='solution' and (type(stage) is not str or not 1<=len(stage)<=64):
            return
        try:
            # Only retain complete, bounded JSON frames. The controller validates
            # each actual solution against the task constraints.
            value=json.dumps(solution,allow_nan=False,default=encode_numpy)
            if len(value)>65536:
                return
            if event=='solution' and value==last_solution:
                return
            if counts[category]==limit:
                counts[category]+=1
                stream.write(json.dumps(dict(frame='progress',event='truncated',category=category))+'\n')
                stream.flush()
                return
            if event=='solution':
                last_solution=value
            if type(planned_stop_s) not in (int,float) or not math.isfinite(planned_stop_s):
                planned_stop_s=None
            entry=dict(frame='progress',event=event,stage=stage if category=='phase' else None,
                       elapsed_s=elapsed,planned_stop_s=planned_stop_s,solution=json.loads(value))
            if type(iterations) is int and iterations >= 0:
                entry['iterations'] = iterations
            if compact:
                slots[('phase', counts[category])] = entry
            else:
                stream.write(json.dumps(entry,allow_nan=False)+'\n')
                stream.flush()
            counts[category]+=1
        except (TypeError,ValueError,OverflowError,RecursionError):
            return
    initial_verified=False; observations=0
    def capture(solution, returned_at_s=None):
        nonlocal observation_error,initial_verified,observations
        final=returned_at_s is not None
        elapsed=returned_at_s if final else time.monotonic()-solver_start
        try:
            matrix=request['instance'].get('distance_matrix',request['instance'].get('processing_times'))
            n=len(matrix)
            if (not isinstance(solution,(list,tuple,np.ndarray)) or len(solution)!=n or
                any(isinstance(x,(bool,np.bool_)) or not isinstance(x,Integral) for x in solution) or
                sorted(solution)!=list(range(n))):
                raise ValueError('invalid research observation permutation')
            if not final:
                observations+=1
                if observations==1 and research['kind']=='common_start':
                    if list(solution)!=research['initial_solution']:
                        raise ValueError('initial solution observation does not match requested start')
                    initial_verified=True
            if final or not trace or (len(trace)<max_snapshots-1 and
                                      fractions and elapsed>=fractions[0]*request['limit']):
                trace.append(dict(solution=[int(x) for x in solution],elapsed_s=elapsed))
                while fractions and elapsed>=fractions[0]*request['limit']:
                    fractions.pop(0)
        except BaseException as e:
            # Sticky failure survives a candidate catching the callback exception.
            observation_error=type(e).__name__+': '+str(e)
            raise
    def observe(*args,**kwargs):
        nonlocal observation_error
        if len(args)!=1 or kwargs:
            observation_error='TypeError: observer(solution) requires exactly one positional argument'
            raise TypeError(observation_error)
        capture(args[0])
    try:
        policy=research.get('trace_policy',{}) if research else {}
        max_snapshots=policy.get('max_snapshots',6)
        fractions=list(policy.get('fractions',[0.1,0.25,0.5,0.75]))
        source = request['source']
        try:
            tree = check_source(source, stage3=stage3)
        except SourceAttributeError as error:
            error_location = [dict(filename='solver.py', lineno=error.lineno, function='<validation>',
                                   source_line=source.splitlines()[error.lineno - 1])]
            raise
        random.seed(request['seed']); np.random.seed(request['seed'] % (2**32))
        if stage3 is not None:
            scope, _ = stage3_namespace('cef_candidate', **stage3)
        else:
            for n in ast.walk(tree):
                if isinstance(n,(ast.Import,ast.ImportFrom)):
                    names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module]
                    if any(name not in SAFE_MODULES for name in names): raise ValueError('import denied')
            def audit(event,args):
                if event=='open' or event.startswith(('socket.','subprocess.','os.','ctypes.','winreg.','shutil.')):
                    raise PermissionError('candidate capability denied: '+event)
            sys.addaudithook(audit)
            def safe_import(name,globals=None,locals=None,fromlist=(),level=0):
                # Array methods resolve loaded NumPy implementation modules through
                # this hook. Resolve only existing objects, without loading modules;
                # source import statements remain limited to SAFE_MODULES above.
                if not level and name.startswith('numpy.') and name in sys.modules:
                    return sys.modules[name] if fromlist else np
                if name not in SAFE_MODULES or level: raise ImportError('import denied: '+str(name))
                return SAFE_MODULES[name]
            allowed={k:v for k,v in vars(builtins).items() if k not in ('open','eval','exec','compile','input','breakpoint','help','globals','locals','vars','getattr','setattr','delattr','__import__')}
            allowed['__import__']=safe_import
            scope={'__builtins__':allowed,'__name__':'cef_candidate'}
        done = Event()
        sampler = (Thread(target=sample_lines, args=(stream, done, get_ident(), interval), daemon=True)
                   if interval is not None else None)
        with contextlib.redirect_stdout(sys.stderr):
            exec(compile(tree,'solver.py','exec'),scope)
        kwargs={}
        if progress:
            observer=report
            if research.get('focus_stage')=='tsp_first_descent':
                def observer(solution=None, **event):
                    if event.get('stage')!='tsp_first_descent':
                        report(solution,**event)

                descent=scope.get('_local_search')
                if callable(descent):
                    initial=research['initial_solution']
                    called=False

                    def observed_descent(*args, **kwargs):
                        nonlocal called
                        route=args[0] if args else kwargs.get('route')
                        matched=not called and isinstance(route,(list,tuple,np.ndarray)) and list(route)==initial
                        called=True
                        if matched:
                            report(route)
                        result=descent(*args,**kwargs)
                        if matched and isinstance(result,(list,tuple)) and len(result)==2:
                            report(result[0],event='phase_end',stage='tsp_first_descent')
                        return result

                    scope['_local_search']=observed_descent
            kwargs={'observer':observer} if research['observer_available'] else {}
            if 'initial_solution' in research:
                kwargs['initial_solution']=research['initial_solution']
        elif research:
            kwargs={'observer':observe}
            if research['kind']=='common_start':
                kwargs['initial_solution']=list(research['initial_solution'])
        solver=scope['solve']
        with contextlib.redirect_stdout(sys.stderr):
            mark('solver_start')
            solver_start=time.monotonic()
            remaining=request['limit']-(solver_start-start)
            if remaining<=0: raise TimeoutError('import exhausted solve budget')
            call_started_ns=time.perf_counter_ns()
            if sampler is not None:
                sampler.start()
            try:
                answer=solver(request['instance'],remaining,request['seed'],**kwargs)
            finally:
                returned_ns=time.perf_counter_ns()
                solver_elapsed=time.monotonic()-solver_start
                done.set()
                if sampler is not None:
                    sampler.join()
                mark('solver_wall_sec',(returned_ns-call_started_ns)/1e9)
                mark('solver_elapsed',solver_elapsed)
                mark('solver_return',returned_ns)
        if research and not progress:
            if observation_error: raise ValueError(observation_error)
            if research['kind']=='common_start' and (not observations or not initial_verified):
                raise ValueError('initial solution was not observed')
            if not observations:
                raise ValueError('research trace requires a solver observation before final return')
            if not isinstance(answer,dict) or 'solution' not in answer: raise ValueError('missing solution')
            capture(answer['solution'],returned_at_s=solver_elapsed)
        result={'answer':answer,'elapsed':time.monotonic()-start,'error':None}
    except BaseException as e:
        if stage3 is not None:
            error_location = error_frames(e, source=source, filename='solver.py')
        elif not error_location:
            for frame,line in traceback.walk_tb(e.__traceback__):
                if frame.f_code.co_filename=='solver.py':
                    error_location.append(dict(filename='solver.py',lineno=line,function=frame.f_code.co_name,source_line=source.splitlines()[line-1] if 0<line<=len(source.splitlines()) else ''))
        result={'answer':None,'elapsed':time.monotonic()-start,'error':type(e).__name__+': '+str(e),'error_location':error_location}
    if compact:
        frames = {id(frame): frame for frame in slots.values()}
        for frame in sorted(frames.values(), key=lambda event: event['elapsed_s']):
            stream.write(json.dumps(frame, allow_nan=False)+'\n')
        stream.flush()
    result['solver_elapsed']=solver_elapsed
    result['cpu_seconds']=time.process_time()-cpu_start
    if progress:
        result['frame']='result'
    if compact:
        result['observer_stats'] = dict(incumbent_improvements=incumbent_improvements)
        if strict:
            result['observer_error'] = observation_error
    if research and not progress:
        result.update(trace=trace,research_kind=research['kind'],initial_solution_verified=initial_verified)
    mark('serialize_start')
    try:
        encoded=json.dumps(result,allow_nan=False,default=encode_numpy)+'\n'
    except (TypeError, ValueError, OverflowError, RecursionError) as error:
        if stage3 is None:
            raise
        result.update(answer=None, error=f'{type(error).__name__}: {error}', error_location=error_frames(error))
        encoded=json.dumps(result,allow_nan=False,default=encode_numpy)+'\n'
    mark('write_start')
    stream.write(encoded); stream.flush()
    mark('write_done')
    timing.close()

if __name__=='__main__': main()
