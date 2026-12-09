"""Per-child CPU accounting, including children killed by a watchdog."""

import errno
import os
import signal
import subprocess
import sys
import time


def kill_process(process, *, metered=False, process_group=False):
    if process_group:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return
    if process.returncode is not None:
        return
    if metered and sys.platform.startswith('linux'):
        # Popen.kill() can reap via poll() before wait4 can collect the usage.
        try:
            os.kill(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        process.kill()


def wait_process(process, timeout=None, *, receipt=None):
    if receipt is None:
        process.wait(timeout)
        return
    if sys.platform.startswith('linux'):
        if process.returncode is not None:
            return
        deadline = None if timeout is None else time.monotonic() + timeout
        interval = .001
        while True:
            pid, status, usage = os.wait4(process.pid, 0 if deadline is None else os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                receipt['process_cpu_s'] = usage.ru_utime + usage.ru_stime
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(process.args, timeout)
            time.sleep(min(interval, remaining))
            interval = min(.05, interval * 2)
    else:
        process.wait(timeout)
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes

            times = ctypes.WinDLL('kernel32', use_last_error=True).GetProcessTimes
            times.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)] * 4)]
            times.restype = wintypes.BOOL
            fields = [wintypes.FILETIME() for _ in range(4)]
            if times(int(process._handle), *(ctypes.byref(field) for field in fields)):
                receipt['process_cpu_s'] = sum(
                    (field.dwHighDateTime << 32) + field.dwLowDateTime for field in fields[2:]) / 1e7


def stop_process(process, *, receipt=None):
    kill_process(process, metered=receipt is not None)
    wait_process(process, receipt=receipt)


def close_process_stdin(process):
    """Close stdin after child shutdown without masking the diagnostic outcome."""
    stdin = process.stdin
    # Popen.__exit__ must not retry a buffered flush to a stopped child.
    process.stdin = None
    if stdin is None or stdin.closed:
        return
    try:
        stdin.close()
    except (BrokenPipeError, ConnectionResetError):
        pass
    except OSError as exc:
        if exc.errno != errno.EPIPE and not (sys.platform == 'win32' and exc.errno == errno.EINVAL):
            raise
