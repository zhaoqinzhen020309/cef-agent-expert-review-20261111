"""Fixed-board evaluator, per-case cache and development-only selection."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from queue import Empty, Queue
from statistics import fmean
import subprocess
import sys
from threading import Lock, Thread
import time

import numpy as np

from cef.fce_whitebox_tools import source_complexity
from cef.patch import digest
from cef.process_cpu import kill_process
from cef.stage3_evolve import Stage3Materials
from cef.stage3_rules import borda_rank
from cef.store import durable_write
from .contract import check_source
from .persistence import Jsonl, read, save
from .subprocess_worker import THREAD_ENV

ORIGIN = 's2025_20261127_173405_588226'
EXTERNAL_SEED = 2025
ROOT = Path(__file__).resolve().parents[2]
READY_TIMEOUT = 30.0


def frozen_board(seed):
    board = Stage3Materials('tsp', seed, dry_run=False)
    if board.frozen is None or len(board.cases) != 64 or (seed == 2025 and board.origin != ORIGIN):
        raise ValueError(f'expected frozen 64-case board, found {board.origin} with {len(board.cases)} cases')
    return board


@lru_cache(maxsize=1)
def tsplib60():
    data = Path(__file__).with_name('tsplib60_data')
    manifest = read(data / 'manifest.json')
    if manifest['suite'] != 'TSPLIB60' or manifest['metric'] != 'tsplib_original_distance_v1':
        raise ValueError('wrong TSPLIB suite or distance protocol')
    cases = {}
    for row in manifest['instances']:
        cid = row['id']
        raw = (data / f'{cid}.tsp').read_bytes()
        if sha256(raw).hexdigest() != row['coordinate_sha256']:
            raise ValueError(f'changed TSPLIB coordinates for {cid}')
        header, section = raw.decode('ascii').split('NODE_COORD_SECTION', 1)
        metadata = {key.strip(): value.strip() for key, _, value in
                    (line.partition(':') for line in header.splitlines())}
        if metadata.get('EDGE_WEIGHT_TYPE') != 'EUC_2D':
            raise ValueError(f'{cid} is not EUC_2D')
        coords = [line.split() for line in section.splitlines() if line.strip() and line.strip() != 'EOF']
        if len(coords) != row['n'] or len(coords) != int(metadata['DIMENSION']):
            raise ValueError(f'incorrect TSPLIB dimension for {cid}')
        if [int(point[0]) for point in coords] != list(range(1, len(coords) + 1)):
            raise ValueError(f'nonsequential TSPLIB ids for {cid}')
        points = np.array([row[1:] for row in coords], dtype=np.float64)
        distances = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        matrix = np.floor(distances + .5).astype(np.int64)
        matrix.flags.writeable = False
        cases[cid] = dict(matrix=matrix, reference=row['reference'])
    if len(cases) != 60:
        raise ValueError('external evaluation requires 60 unique instances')
    return cases


def _terminate(process):
    if os.name == 'nt' and process.poll() is None:
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=False)
    kill_process(process, process_group=os.name != 'nt')
    process.wait(timeout=10)


class WorkerStartupError(RuntimeError):
    pass


class Evaluator:
    def __init__(self, ledger, board, *, seed, workers, dev_limit, ext_limit):
        self.ledger, self.board = ledger, board
        self.seed, self.workers, self.limits = seed, workers, {'dev': dev_limit, 'external': ext_limit}
        self.cache = Jsonl(ledger / 'case_cache.jsonl')
        self.anchor_path = ledger / 'anchor_scales.json'
        self.anchors = read(self.anchor_path, {})
        self.initial_id = read(ledger / 'initial_source_id.json')
        self.records = {}
        self.reload()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.processes = set()
        self.lock = Lock()
        self.stopping = False
        self.matrices = {}
        self.external_cases = None

    @staticmethod
    def key(row):
        return tuple(row[k] for k in ('source_sha256', 'split', 'case_id', 'seed', 'time_limit_s'))

    def reload(self):
        records = self.cache.read()
        self.records = {self.key(row): row for row in records}
        # Rebuild only missing anchors after a stop between the case commit and anchor commit.
        for row in records:
            if row['split'] == 'dev' and row['objective'] is not None:
                self.anchors.setdefault(row['case_id'], row['objective'])
        if self.anchors and read(self.anchor_path) != self.anchors:
            save(self.anchor_path, self.anchors)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._stop()

    def _stop(self):
        with self.lock:
            self.stopping = True
            for process in self.processes:
                _terminate(process)
        self.pool.shutdown(wait=False, cancel_futures=True)

    def _matrix_path(self, split, cid):
        key = (split, cid)
        if key not in self.matrices:
            matrix = (np.asarray(self.board.instance(cid)['distance_matrix'], dtype=np.float64)
                      if split == 'dev' else self.external_cases[cid]['matrix'])
            buffer = BytesIO()
            np.save(buffer, matrix, allow_pickle=False)
            path = self.ledger / 'npy_matrices' / f'{split}-{cid}.npy'
            if not path.is_file() or path.read_bytes() != buffer.getbuffer():
                durable_write(path, buffer.getvalue())
            self.matrices[key] = path
        return self.matrices[key]

    def _case(self, row, matrix, source):
        limit = row['time_limit_s']
        env = {key: value for key, value in os.environ.items()
               if key.upper() in {'PATH', 'SYSTEMROOT', 'WINDIR', 'TEMP', 'TMP', 'LANG', 'LC_ALL'}}
        env.update(THREAD_ENV, PYTHONUTF8='1')
        with self.lock:
            if self.stopping:
                raise WorkerStartupError('evaluation stopped')
            process = subprocess.Popen(
                [sys.executable, '-m', 'cef.baselines_ext.subprocess_worker'], cwd=ROOT,
                env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, encoding='utf-8', start_new_session=os.name != 'nt',
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0)
            self.processes.add(process)
        events = Queue()

        def receive():
            try:
                for line in process.stdout:
                    events.put(json.loads(line))
            finally:
                events.put(None)

        reader = Thread(target=receive, daemon=True)
        reader.start()
        value, error, used, invalid = None, None, 0.0, False
        try:
            print(json.dumps(dict(matrix=str(matrix.resolve()), source=source, limit=limit,
                                  seed=row['seed'])), file=process.stdin, flush=True)
            try:
                first = events.get(timeout=READY_TIMEOUT)
            except Empty as exc:
                raise WorkerStartupError(f'READY timeout for {row["case_id"]}') from exc
            if not first or not first.get('ready'):
                raise WorkerStartupError(f'worker did not reach READY for {row["case_id"]}')
            deadline = time.monotonic() + limit + 0.1
            print('start', file=process.stdin, flush=True)
            while True:
                try:
                    event = events.get(timeout=max(0, deadline - time.monotonic()))
                except Empty:
                    error, used = 'time limit exceeded', limit
                    break
                if event is None:
                    value, error = None, f'worker exited without a result ({process.poll()})'
                    break
                invalid |= event.get('invalid', False)
                elapsed = event.get('time_used', used)
                if elapsed <= limit and 'incumbent' in event:
                    value, used = event['incumbent'], elapsed
                if 'objective' in event:
                    if elapsed <= limit:
                        value, error, used = event['objective'], event['error'], elapsed
                    else:
                        error, used = 'time limit exceeded', limit
                    break
        finally:
            with self.lock:
                if process in self.processes:
                    _terminate(process)
                    self.processes.remove(process)
            process.stdin.close()
            reader.join(timeout=1)
            process.stdout.close()
        return dict(row, objective=None if invalid else value, error=error, time_used=used)

    def evaluate(self, source, cases=None, *, split='dev'):
        if split == 'external' and self.external_cases is None:
            self.external_cases = tsplib60()
        ids = self.board.cases if split == 'dev' else self.external_cases
        cases = list(ids if cases is None else cases)
        if len(set(cases)) != len(cases) or any(cid not in ids for cid in cases):
            raise ValueError('case selection must use unique case IDs from its split')
        source = source.rstrip() + '\n'
        sid = digest(source)
        path = self.ledger / 'sources' / (sid + '.py')
        if not path.is_file():
            durable_write(path, source)
        try:
            check_source(source)
        except (ValueError, SyntaxError) as exc:
            validation_error = str(exc)
        else:
            validation_error = None
        keys = []
        pending = {}
        try:
            for cid in cases:
                row = dict(source_sha256=sid, source_id=sid, split=split, case_id=cid,
                           seed=self.seed if split == 'dev' else EXTERNAL_SEED, time_limit_s=self.limits[split])
                key = self.key(row)
                keys.append(key)
                if key in self.records:
                    continue
                if validation_error:
                    self._record(dict(row, objective=None, error=validation_error, time_used=0.0))
                else:
                    future = self.pool.submit(self._case, row, self._matrix_path(split, cid), source)
                    pending[future] = cid
            for future in as_completed(pending):
                self._record(future.result())
        except BaseException:
            self._stop()
            raise
        return [self.with_score(self.records[key]) for key in keys]

    def seed_receipts(self, code, rows):
        self.initial_id = digest(code)
        save(self.ledger / 'initial_source_id.json', self.initial_id)
        for row in rows:
            if row['source_id'] == self.initial_id and self.key(row) not in self.records:
                self._record(row)

    def _record(self, row):
        self.cache.append(row)
        self.records[self.key(row)] = row
        cid, value = row['case_id'], row['objective']
        if row['split'] == 'dev' and value is not None and cid not in self.anchors:
            self.anchors[cid] = value
            save(self.anchor_path, self.anchors)

    def with_score(self, row):
        cid, value = row['case_id'], row['objective']
        score = self.anchors[cid] / value if row['split'] == 'dev' and value else 0.0
        return dict(row, stationary_score=score)

    def source(self, sid):
        source = (self.ledger / 'sources' / (sid + '.py')).read_bytes().decode('utf-8')
        if digest(source) != sid:
            raise ValueError('candidate source hash mismatch')
        return source

    def champion(self):
        self.reload()
        profiles, history = {}, []
        for row in self.records.values():
            if (row['split'] != 'dev' or row['seed'] != self.seed or
                    row['time_limit_s'] != self.limits['dev']):
                continue
            cid, value = row['case_id'], row['objective']
            profiles.setdefault(row['source_id'], {})[cid] = value
            history.append((cid, value))
        complete = {sid: values for sid, values in profiles.items() if values.keys() == self.board.cases.keys()}
        pool = {sid: dict(values=values, **source_complexity(self.source(sid)))
                for sid, values in complete.items() if any(value is not None for value in values.values())}
        ranking = borda_rank(pool, scorer='relative_best', history=history)
        return (ranking[0] if ranking else None), len(complete)

    def external(self, source):
        rows = self.evaluate(source, split='external')
        for row in rows:
            reference = self.external_cases[row['case_id']]['reference']
            value = row['objective']
            row.update(reference=reference, gap_pct=None if value is None else 100 * (value / reference - 1))
        legal = [row['gap_pct'] for row in rows if row['gap_pct'] is not None]
        return dict(suite='TSPLIB60', evaluation_seed=EXTERNAL_SEED, legal_cases=len(legal), cases=rows,
                    mean_gap_pct=fmean(legal) if len(legal) == 60 else None)
