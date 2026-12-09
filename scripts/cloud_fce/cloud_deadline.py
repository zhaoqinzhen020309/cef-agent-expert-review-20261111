"""Bound native HTTP waits even when transport cleanup stalls."""

import asyncio
from threading import Thread

import httpx

try:
    from asyncio import timeout as async_timeout
except ImportError:
    from async_timeout import timeout as async_timeout


def network_timeouts(total):
    return httpx.Timeout(total, connect=min(15.0, total), read=min(60.0, total),
                         write=min(30.0, total), pool=min(15.0, total))


def receive_with_deadline(receive, request, timeout, state):
    local_state = dict(state)
    errors = []

    def worker():
        try:
            asyncio.run(receive(request, timeout, local_state))
        except BaseException as error:
            errors.append(error)

    thread = Thread(target=worker, name='cef-native-http', daemon=True)
    thread.start()
    thread.join(timeout + 2.0)
    if thread.is_alive():
        raise TimeoutError('native response exceeded its host deadline')
    state.update(local_state)
    if errors:
        raise errors[0]
