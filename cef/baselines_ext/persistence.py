"""Durable, single-owner checkpoints and append-only measurements."""

import json
import os
from threading import Lock

from cef.store import durable_mkdir, durable_write


def encoded(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def save(path, value):
    durable_write(path, encoded(value) + '\n')


def read(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


class Jsonl:
    def __init__(self, path):
        self.path = path
        self.lock = Lock()
        self.clean_tail = False

    def read(self):
        with self.lock:
            if not self.path.is_file():
                return []
            data = self.path.read_bytes()
            # Newline is the commit marker. Malformed committed records still fail.
            return [json.loads(row) for row in data.split(b'\n')[:-1]]

    def append(self, value):
        line = (encoded(value) + '\n').encode('utf-8')
        with self.lock:
            durable_mkdir(self.path.parent)
            existed = self.path.exists()
            with self.path.open('a+b') as stream:
                if not self.clean_tail:
                    stream.seek(0)
                    data = stream.read()
                    offset = data.rfind(b'\n') + 1
                    if offset != len(data):
                        stream.truncate(offset)
                    self.clean_tail = True
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
            if not existed and os.name != 'nt':
                fd = os.open(self.path.parent, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
