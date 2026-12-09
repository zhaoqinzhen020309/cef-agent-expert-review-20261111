"""Controller owns timing, scoring, fresh-state isolation and process lifetime."""
import copy,json,math,os,subprocess,sys,tempfile,time
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from threading import Event
from .patch import STAGE3_MEMORY_MB, check_source, error_frames, observer_capable
from .process_cpu import close_process_stdin, kill_process, stop_process, wait_process
from .solver_progress import DEFAULT_FRACTIONS, parse_progress

DEADLINE_TOLERANCE_S=0.25
_DEFAULT_COMPLETION_WAIT=object()

def _worker_exchange(process, wire, start, watchdog_s, total_timeout_s, record, *, meter_cpu=False, kill_tree=None):
    """Drain both output pipes before feeding the request, including startup."""
    ready = Future()
    go = Event()
    send_go = False
    chunks = []
    capacity = 9_000_000
    timeout = None

    def drain_stdout():
        nonlocal capacity
        try:
            ready.set_result(process.stdout.readline(64).strip() == 'READY')
        except Exception as error:
            ready.set_exception(error)
            raise
        while chunk := process.stdout.read(65536):
            if capacity > 0:
                chunks.append(chunk[:capacity])
            capacity -= len(chunk)

    def drain_stderr():
        while process.stderr.buffer.read(65536):
            pass

    def feed():
        with process.stdin:
            process.stdin.write(wire)
            process.stdin.flush()
            go.wait()
            if send_go:
                process.stdin.write('GO\n')

    with ThreadPoolExecutor(max_workers=3) as pool:
        stdout = pool.submit(drain_stdout)
        stderr = pool.submit(drain_stderr)
        writer = pool.submit(feed)
        solve_start = None
        try:
            remaining = total_timeout_s - (time.monotonic() - start) if total_timeout_s is not None else 20
            if remaining <= 0:
                raise subprocess.TimeoutExpired('worker startup', total_timeout_s)
            try:
                initialized = ready.result(timeout=min(20, remaining))
            except FutureTimeout as error:
                raise TimeoutError('worker startup timeout') from error
            if not initialized:
                raise RuntimeError('worker failed to initialize')
            solve_start = time.monotonic()
            record['overhead_s'] = solve_start - start
            budget = watchdog_s if total_timeout_s is None else min(watchdog_s, total_timeout_s - record['overhead_s'])
            if budget <= 0:
                raise subprocess.TimeoutExpired('analysis', total_timeout_s)
            send_go = True
            go.set()
            wait_process(process, budget, receipt=record if meter_cpu else None)
            if kill_tree:
                kill_tree()
                kill_tree = None
            writer.result()
            stdout.result()
            stderr.result()
        except subprocess.TimeoutExpired as error:
            timeout = error
        finally:
            if solve_start is not None:
                record['elapsed'] = record['observed_wait_s'] = time.monotonic() - solve_start
            go.set()
            if kill_tree:
                kill_tree()
            if meter_cpu:
                stop_process(process, receipt=record)
            elif process.poll() is None:
                process.kill()
                process.wait()
    output = ''.join(chunks)
    if timeout is not None:
        timeout.output = output
        timeout.output_truncated = capacity < 0
        raise timeout
    return output, capacity < 0


def _worker_timing(path, record):
    if not path.exists():
        return
    events = {}
    for line in path.read_bytes().splitlines(keepends=True):
        if line.endswith(b'\n'):
            name, instant = json.loads(line)
            events[name] = instant
    record['solver_wall_sec'] = events.get('solver_wall_sec')
    record['solver_elapsed'] = events.get('solver_elapsed')
    spans = dict(postprocess_s=('solver_return', 'serialize_start'),
                 result_serialize_s=('serialize_start', 'write_start'),
                 result_write_s=('write_start', 'write_done'))
    timing = {name: (events[end] - events[begin])/1e9 for name,(begin,end) in spans.items()
              if begin in events and end in events}
    if events:
        record['ipc_timing'] = dict(timing, last_worker_milestone=next(reversed(events)),
                                    worker_timestamps_ns={k:v for k,v in events.items() if k not in ('solver_elapsed','solver_wall_sec')})


def deadline_exceeded(elapsed,limit):
    """Allow the fixed solve-time tolerance independently of IPC grace."""
    return elapsed>limit+DEADLINE_TOLERANCE_S

class Runner:
    def __init__(self,time_limit_s=60,memory_mb=None,*,completion_wait_s=_DEFAULT_COMPLETION_WAIT,stage3=None):
        if completion_wait_s is _DEFAULT_COMPLETION_WAIT:
            self._completion_wait_override=None
        else:
            if isinstance(completion_wait_s,bool) or not isinstance(completion_wait_s,(int,float)) or not math.isfinite(completion_wait_s) or completion_wait_s<0:
                raise ValueError("completion_wait_s must be nonnegative and finite")
            self._completion_wait_override=completion_wait_s
        self.limit,self._memory_mb=time_limit_s,memory_mb
        self.stage3 = stage3

    @property
    def memory_mb(self):
        if self._memory_mb is not None:
            return self._memory_mb
        return STAGE3_MEMORY_MB if self.stage3 is not None and sys.platform.startswith('linux') else 1024

    def _completion_wait(self,limit):
        if self._completion_wait_override is not None:
            return self._completion_wait_override
        return max(2.0,0.05*limit)

    @property
    def completion_wait_s(self):
        return self._completion_wait(self.limit)

    def case(self,source,adapter,instance,seed,on_started=None,total_timeout_s=None,*,research_request=None):
        start=time.monotonic(); p=None; job=None
        limit=self.limit
        live=False
        meter_cpu=False
        record=dict(valid=False,objective=None,fitness=None,error=None,error_location=[],
                    elapsed=0.,solver_elapsed=None,solver_wall_sec=None,observed_wait_s=0.,overhead_s=0.,seed=seed,started=False)
        try:
            request=copy.deepcopy(research_request)
            live=isinstance(request,dict) and request.get('kind')=='progress'
            meter_cpu=live and request.get('meter_cpu',False)
            common=isinstance(request,dict) and 'initial_solution' in request
            tree=check_source(source,require_research=request is not None and (not live or common),
                              stage3=self.stage3)
            if request is not None:
                if not isinstance(request,dict) or request.get('kind') not in ('trace','common_start','progress'):
                    raise ValueError('invalid research request kind')
                record.update(research_kind=request['kind'],trace=[],initial_solution_verified=False,cpu_seconds=None)
                local=request.get('local_limit_s',self.limit)
                if isinstance(local,bool) or not isinstance(local,(int,float)) or not math.isfinite(local) or not 0<local<=self.limit:
                    raise ValueError('invalid research local_limit_s')
                if request['kind']=='trace' and local!=self.limit:
                    raise ValueError('training trace must use the formal solve limit')
                limit=local
                if live:
                    request['observer_available']=observer_capable(tree)
                    interval=request.get('sample_interval_s')
                    if interval is not None and (type(interval) not in (int,float) or not 0.002<=interval<=1):
                        raise ValueError('invalid leaf sampling interval')
                if request['kind']=='common_start' or live and common:
                    if 'initial_solution' not in request: raise ValueError('initial solution required')
                    adapter.objective(instance,request['initial_solution'])
                    if not live:
                        request['initial_solution']=[int(x) for x in request['initial_solution']]
                policy=request.get('trace_policy',{})
                if not isinstance(policy,dict): raise ValueError('invalid trace_policy')
                maximum=policy.get('max_snapshots',6)
                fractions=policy.get('fractions',DEFAULT_FRACTIONS if live else [0.1,0.25,0.5,0.75])
                if isinstance(maximum,bool) or not isinstance(maximum,int) or not 2<=maximum<=6:
                    raise ValueError('trace max_snapshots must be 2..6')
                if (not isinstance(fractions,(list,tuple)) or len(fractions)>4 or
                    any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or not 0<x<1 for x in fractions) or
                    list(fractions)!=sorted(set(fractions))):
                    raise ValueError('trace fractions must be increasing finite fractions')
            env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('KEY','TOKEN','SECRET','PASSWORD','PROXY'))}
            env.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONHASHSEED=str(seed),PYTHONDONTWRITEBYTECODE='1')
            payload=dict(source=source,instance=adapter.solver_input(instance),seed=seed,limit=limit)
            if request is not None: payload['research_request']=request
            if self.stage3 is not None:
                payload.update(stage3_sandbox=self.stage3, memory_mb=self.memory_mb)
            elif live and request.get('strict_observer'):
                payload['memory_mb']=self.memory_mb
            command=[sys.executable,'-I']
            if self.stage3 is not None:
                command.append('-B')
            if live:command.extend(('-X','utf8'))
            command.extend(('-u',str(Path(__file__).with_name('worker.py'))))
            wire=json.dumps(payload)+'\n'
            with tempfile.TemporaryDirectory(prefix='cef_case_') as cwd:
                timing_path = Path(cwd)/'worker_timing.jsonl'
                process_group = self.stage3 is not None and os.name == 'posix'
                p=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                   text=True,encoding='utf-8',cwd=cwd,env=env,start_new_session=process_group)
                kill_tree = (lambda: kill_process(p, process_group=True)) if process_group else None
                try:
                    record['started']=True
                    if on_started: on_started()
                    if sys.platform=='win32':
                        import ctypes
                        from agent_ahd.core import windows_job as wj

                        job=wj.WindowsJob.create(); job.assign_pid(p.pid)
                        info=wj._JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                        info.BasicLimitInformation.LimitFlags=0x2000|0x100
                        info.ProcessMemoryLimit=int(self.memory_mb*1024*1024)
                        if not wj._kernel32.SetInformationJobObject(job._handle,9,ctypes.byref(info),ctypes.sizeof(info)):
                            raise RuntimeError('worker memory cap failed')
                        if self.stage3 is not None:
                            kill_tree = lambda: job.terminate_and_wait(timeout_sec=2)
                    stdout, truncated = _worker_exchange(p, wire, start, limit+self._completion_wait(limit),
                                                         total_timeout_s, record, meter_cpu=meter_cpu, kill_tree=kill_tree)
                except subprocess.TimeoutExpired as error:
                    if live:
                        _,record['trace'],record['progress']=parse_progress(error.output,adapter,instance,limit,request)
                        if getattr(error, 'output_truncated', False):
                            record['progress']['truncated']=True
                        record['initial_solution_verified']=record['progress']['initial_solution_verified']
                    raise
                finally:
                    if meter_cpu:
                        stop_process(p, receipt=record)
                    elif p.poll() is None:
                        p.kill()
                        p.wait()
                    _worker_timing(timing_path, record)
                if truncated:
                    raise ValueError('oversized worker result')
                if live:
                    result,record['trace'],record['progress']=parse_progress(stdout,adapter,instance,limit,request)
                    record['initial_solution_verified']=record['progress']['initial_solution_verified']
                    if result is None:raise ValueError('worker result missing')
                else:
                    if len(stdout)>2_000_000: raise ValueError('oversized worker result')
                    result=json.loads(stdout)
                solver_elapsed=result['solver_elapsed']
                record['solver_elapsed']=solver_elapsed
                if solver_elapsed is not None:
                    record['elapsed']=solver_elapsed
                if live and common and not record['initial_solution_verified'] and not result['error']:
                    raise ValueError('initial solution was not verified')
                record['cpu_seconds']=result.get('cpu_seconds')
                record['error_location']=result.get('error_location',[])
                if request is not None and not live:
                    trace=result.get('trace')
                    if not isinstance(trace,list) or len(trace)>policy.get('max_snapshots',6):
                        raise ValueError('invalid worker research trace')
                    verified=[]; previous=-1.
                    for snapshot in trace:
                        elapsed=snapshot['elapsed_s']
                        if not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed<previous or elapsed<0 or elapsed>solver_elapsed:
                            raise ValueError('invalid research trace timestamp')
                        objective=adapter.objective(instance,snapshot['solution'])
                        verified.append(dict(solution=list(snapshot['solution']),elapsed_s=elapsed,objective=objective))
                        previous=elapsed
                    record['trace']=verified
                    if request['kind']=='common_start':
                        record['initial_solution_verified']=bool(verified and verified[0]['solution']==request['initial_solution'] and result.get('initial_solution_verified'))
                        if not result['error'] and not record['initial_solution_verified']:
                            raise ValueError('initial solution was not verified')
                    if verified:
                        baseline=adapter.objective(instance,request['initial_solution']) if request['kind']=='common_start' else verified[0]['objective']
                        # Sparse retained observations do not identify the actual
                        # first improvement between callback sampling positions.
                        record['first_retained_improvement_s']=next((row['elapsed_s'] for row in verified if row['objective']<baseline),None)
                if result['error']:
                    if self.stage3 is not None:
                        record['error'] = result['error']
                        return record
                    raise ValueError(result['error'])
                record['deadline_tolerance_s']=DEADLINE_TOLERANCE_S
                if deadline_exceeded(solver_elapsed,limit): raise TimeoutError('candidate late return')
                answer=result['answer']
                if not isinstance(answer,dict) or 'solution' not in answer: raise ValueError('missing solution')
                objective,fitness=adapter.score(instance,answer['solution'])
                record.update(valid=True,objective=objective,fitness=fitness,solution=answer['solution'])
        except subprocess.TimeoutExpired:
            record['error']='TimeoutError: external solve deadline'
        except Exception as e:
            record['error']=type(e).__name__+': '+str(e)
            if self.stage3 is not None and not record['error_location']:
                record['error_location'] = error_frames(e, source=source, filename='solver.py') or error_frames(e)
        finally:
            if 'progress' in record:
                status='returned' if record['valid'] else 'deadline' if record['error'].startswith('TimeoutError:') else 'failed'
                record['progress'].update(termination=status,returned_at_s=record['elapsed'] if record['valid'] else None)
            if job:
                try:
                    job.terminate_and_wait(timeout_sec=2)
                    import ctypes
                    from agent_ahd.core import windows_job as wj
                    info=wj._JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                    if wj._kernel32.QueryInformationJobObject(job._handle,9,ctypes.byref(info),ctypes.sizeof(info),None):
                        record['memory_peak_bytes']=int(info.PeakProcessMemoryUsed)
                finally: job.close()
            if p and p.poll() is None: p.kill(); p.wait()
            if p:
                close_process_stdin(p)
                for pipe in (p.stdout,p.stderr):
                    if pipe and not pipe.closed: pipe.close()
            record['wallclock_s']=time.monotonic()-start
            record['isolation']='fresh process, sanitized env, AST/import/builtin restrictions, audit deny filesystem/network/process; Windows Job memory+tree cap. Not a hostile-code OS sandbox.'
        return record
