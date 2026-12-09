"""Coordinate-only material and a single full-budget execution ledger for FCE."""
import hashlib
import io
import math
import platform
from pathlib import Path

import numpy as np

from .instance_design import check_generator, generate_coordinates, validate_coordinates
from .parallel import completed_tasks
from .runner import Runner
from .stable_selection import ObjectiveAdapter
from .store import Archive, canonical, digest
from .task_tools import _atomic
from .tasks import TaskAdapter
from .fce_rules import early_regret


TRACE_REQUEST = dict(kind='progress', compact_incumbent_trace=True,
                     trace_policy=dict(fractions=[0.2, 0.5, 0.75]))


def coordinate_hash(points):
    return hashlib.sha256(np.ascontiguousarray(points, dtype='<f8')).hexdigest()


class SyntheticTSP:
    """The TSP-specific material adapter. No recipes, manifests or external cases."""

    def __init__(self, root, profile, archive):
        self.root = Path(root)
        self.profile = profile
        self.archive = archive
        self.adapter = ObjectiveAdapter(TaskAdapter('tsp'))
        self.cases = {c['id']: c for c in archive.of('synthetic_case')}
        self.designs = {r['design']: r['cases'] for r in archive.of('generator_batch')}

    @property
    def contract(self):
        return dict(bounds='finite distinct points in [0,1]^2',
                    n_cities=self.profile['city_range'],
                    training_distance='unrounded Euclidean distance, original continuous matrix',
                    generator='def generate(n_cities, seed, parameters): return coordinates')

    def generate(self, role, source, parameters, sizes, label):
        if not isinstance(source, str) or len(source) > 40000 or not isinstance(parameters, dict):
            raise ValueError('supply a Python generator source and parameter object')
        if not isinstance(label, str) or not label.strip() or len(label) > 160:
            raise ValueError('provide a short hypothesis and distinct label for each batch')
        low, high = self.profile['city_range']
        if (not isinstance(sizes, list) or not sizes or
                any(type(n) is not int or not low <= n <= high for n in sizes)):
            raise ValueError(f'city counts must be integers in [{low}, {high}]')
        check_generator(source)
        source_id = self.archive.source(source)
        design = digest(canonical([role, source_id, parameters, sizes, label, self.profile['seed']]))
        if design in self.designs:
            return self.designs[design]
        jobs = []
        for index, n in enumerate(sizes):
            seed = int(digest(f'{design}:{index}')[:8], 16)
            jobs.append((index, n, seed))

        def generate(job):
            index, n, seed = job
            points = generate_coordinates(source, parameters, n, seed)
            points = np.asarray(points, dtype='<f8')
            digest_points = coordinate_hash(points)
            ordering = np.lexsort((points[:, 1], points[:, 0]))
            geometry = coordinate_hash(points[ordering])
            return index, points, dict(id=digest_points, geometry=geometry, n=n, generator=source_id,
                                       parameters=parameters, seed=seed, hypothesis=label)

        output = {}
        for _, (index, points, row) in completed_tasks(jobs, generate, self.profile['workers']):
            cid = row['id']
            self._store(points, row)
            output[index] = cid
        ordered = [output[i] for i in range(len(sizes))]
        self.archive.add('generator_batch', dict(design=design, cases=ordered))
        self.designs[design] = ordered
        return ordered

    def _store(self, points, row):
        cid = row['id']
        if cid not in self.cases:
            payload = io.BytesIO()
            np.save(payload, points, allow_pickle=False)
            _atomic(self.root / 'coordinates' / (cid + '.npy'), payload.getvalue())
            self.archive.add('synthetic_case', row)
            self.cases[cid] = row

    def relabel(self, cid):
        points = self.load(cid)
        permutation = np.random.default_rng(self.profile['seed']).permutation(len(points))
        if np.array_equal(permutation, np.arange(len(points))) and len(points) >= 2:
            permutation[[0, 1]] = permutation[[1, 0]]
        changed = points[permutation]
        row = dict(self.cases[cid], id=coordinate_hash(changed), relabel_of=cid)
        self._store(changed, row)
        return row['id']

    def load(self, cid):
        row = self.cases[cid]
        points = np.load(self.root / 'coordinates' / (cid + '.npy'), allow_pickle=False)
        if coordinate_hash(points) != cid or points.shape != (row['n'], 2):
            raise ValueError('synthetic coordinate receipt mismatch')
        return validate_coordinates(points, row['n'])

    def instance(self, cid):
        points = self.load(cid)
        distance = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        return dict(distance_matrix=distance.tolist())

    def describe(self, cases):
        return [dict(id=cid, n=self.cases[cid]['n'], hypothesis=self.cases[cid]['hypothesis'])
                for cid in cases]

    def distinct(self, cases, *, against=()):
        geometry = {self.cases[c]['geometry'] for c in against}
        unique = []
        for cid in cases:
            key = self.cases[cid]['geometry']
            if key not in geometry:
                geometry.add(key)
                unique.append(cid)
        return unique


def relabel_score(full_length, short_lengths):
    first, second = short_lengths
    if any(v is None or not math.isfinite(v) or v <= 0 for v in short_lengths):
        return 1.0
    same_budget_gap = 0.0 if math.isclose(first, second, rel_tol=1e-12) else abs(math.log(first / second))
    best = min(short_lengths)
    beat_full = math.log(full_length / best) if best < full_length * (1.0 - 1e-12) else 0.0
    return max(same_budget_gap, beat_full)


def measurement_identity(profile):
    host = (platform.node(), platform.system(), platform.machine(), platform.processor())
    identity = dict(hardware_tag=profile.get('hardware_tag') or digest(canonical(host)),
                    workers=profile['workers'], time_limit_s=float(profile['seconds']),
                    solver_seed=profile.get('solver_seed', profile['seed']))
    if 'measurement_protocol' in profile:
        identity['measurement_protocol'] = profile['measurement_protocol']
    return identity


class TrainingLedger:
    """Probe, formal board and frontier share exactly the same execution contract."""

    def __init__(self, root, profile, materials, sources, *, allow_empty_worker_change=False):
        self.archive = Archive(Path(root) / 'measurements')
        self.profile = profile
        self.materials = materials
        self.sources = sources
        self.adapter = materials.adapter
        self.identity = measurement_identity(profile)
        existing = self.archive.of('measurement_identity')
        if not self.archive.records:
            self.archive.add('measurement_identity', self.identity)
        elif not existing or existing[-1] != self.identity:
            legacy = {key: value for key, value in self.identity.items() if key != 'workers'}
            if existing == [legacy] and allow_empty_worker_change:
                # A legacy run can read its own old receipts. It cannot export them as stamped data.
                self.identity = legacy
            elif (allow_empty_worker_change and existing
                  and not any(r['kind'] != 'measurement_identity' for r in self.archive.records)
                  and dict(existing[-1], workers=profile['workers']) == self.identity):
                self.archive.add('measurement_identity', self.identity)
            else:
                raise ValueError('measurement identity mismatch or missing metadata')
        self.runner = Runner(profile['seconds'])
        self.records = self._cache_rows(self.archive)
        self.relabels = {(row['source'], row['case']): row['record']
                         for row in self.archive.of('relabel_measurement')}
        self.relabel_runner = Runner(min(10.0, 0.2 * profile['seconds']))

    def case_seed(self, case):
        seed = self.identity['solver_seed']
        return seed[case] if isinstance(seed, dict) else seed

    def _cache_rows(self, archive):
        rows = {}
        for row in archive.of('measurement'):
            if (row['seconds'] != self.identity['time_limit_s'] or
                    row['seed'] != self.case_seed(row['case']) or
                    row['record'].get('seed', row['seed']) != row['seed']):
                raise ValueError('measurement identity differs from a case receipt')
            key = row['source'], row['case']
            if key in rows and rows[key] != row['record']:
                raise ValueError('conflicting measurements for one source and case')
            rows[key] = row['record']
        return rows

    def import_cache(self, source, *, sources=None, cases=None):
        archive = source.archive if isinstance(source, TrainingLedger) else source
        if 'workers' not in self.identity or archive.of('measurement_identity')[-1:] != [self.identity]:
            raise ValueError('measurement identity mismatch or missing metadata in source cache')
        # Validate all rows before making any of the imported measurements visible.
        rows = {k: v for k, v in self._cache_rows(archive).items()
                if (sources is None or k[0] in sources) and (cases is None or k[1] in cases)}
        if any(k in self.records and self.records[k] != row for k, row in rows.items()):
            raise ValueError('conflicting cached measurements for one source and case')
        self.records.update(rows)
        return rows

    def evaluate(self, sources, cases, *, stop_on_invalid=False):
        cases = list(cases)
        keys = list(dict.fromkeys((source, case) for case in cases for source in sources))
        missing = [key for key in keys if key not in self.records]
        if missing:
            print(f'Training | new={len(missing)} | reused={len(keys)-len(missing)}', flush=True)
        source_cache = {source: self.sources.read_source(source)
                        for source in dict.fromkeys(sid for sid, _ in missing)}

        def solve(key):
            source, case = key
            return self._measure(source_cache[source], case)

        stopped = False

        def available():
            for key in missing:
                if stopped:
                    break
                yield key

        for (source, case), result in completed_tasks(available(), solve, self.profile['workers']):
            self.archive.add('measurement', dict(source=source, case=case, seed=self.case_seed(case),
                                                 seconds=self.profile['seconds'], record=result))
            self.records[source, case] = result
            stopped |= stop_on_invalid and not result['valid']
        return {source: [self.records[source, case] for case in cases if (source, case) in self.records]
                for source in sources}

    def _measure(self, source, case):
        result = self.runner.case(source, self.adapter, self.materials.instance(case),
                                  self.case_seed(case), research_request=TRACE_REQUEST)
        best = result.get('progress', {}).get('best_observed')
        if (result['valid'] and best is not None and result['objective'] > best['objective']
                and not math.isclose(result['objective'], best['objective'], rel_tol=1e-12)):
            result.update(valid=False, error='returned tour worse than verified incumbent')
        result['self_regret'] = (early_regret(result, self.profile['seconds'])
                                 if result.get('progress', {}).get('first_feasible') else None)
        result.pop('solution', None)
        result.pop('trace', None)
        return result

    def paired_probe(self, source, references, journal, probe_key):
        saved = {row['case']: row['records'] for row in journal.of('probe_pair') if row['key'] == probe_key}
        cases = [cid for cid in references if cid not in saved]
        if not cases:
            return saved
        codes = {sid: self.sources.read_source(sid) for sid in {source, *references.values()}}
        workers = self.profile['workers']
        width = max(1, workers // 2)
        print(f'Paired probe | new={len(cases)} | resumed={len(saved)} | workers={workers}', flush=True)

        def solve(job):
            cid, side = job
            return self._measure(codes[source if side == 0 else references[cid]], cid)

        for offset in range(0, len(cases), width):
            jobs = [(cid, side) for cid in cases[offset:offset + width] for side in (0, 1)]
            partial = {cid: [None, None] for cid, _ in jobs}
            for (cid, side), record in completed_tasks(jobs, solve, workers):
                pair = partial[cid]
                pair[side] = record
                if all(item is not None for item in pair):
                    journal.add('probe_pair', dict(key=probe_key, case=cid, records=pair))
                    saved[cid] = pair
        return saved

    def measure_relabels(self, source, cases):
        missing = [case for case in dict.fromkeys(cases) if (source, case) not in self.relabels
                   and self.records[source, case]['self_regret'] is not None]
        pending = [case for case in missing if self.records[source, case]['self_regret'] <= 1e-4]
        if not pending:
            return
        code = self.sources.read_source(source)
        print(f'Relabel | new={2 * len(pending)} | seconds={self.relabel_runner.limit:g}', flush=True)

        def work(job):
            cid, index = job
            material = self.materials.instance(cid)
            matrix = np.asarray(material['distance_matrix'])
            nonce = f"{self.profile['seed']}:{cid}:{index}"
            permutation = np.random.default_rng(int(digest('permutation:' + nonce)[:16], 16)).permutation(len(matrix))
            if permutation[0] == 0:
                permutation[0], permutation[1] = permutation[1], permutation[0]
            seed = int(digest('solver:' + nonce)[:8], 16)
            instance = dict(distance_matrix=matrix[np.ix_(permutation, permutation)].tolist())
            result = self.relabel_runner.case(code, self.adapter, instance, seed)
            length = None
            error = result.get('error')
            if result['valid']:
                try:
                    route = [int(permutation[city]) for city in result['solution']]
                    length = self.adapter.objective(material, route)
                except (IndexError, ValueError, TypeError) as exc:
                    error = str(exc)
            return dict(index=index, seed=seed, objective=length, error=error,
                        solver_elapsed=result.get('solver_elapsed'))

        partial = {}
        jobs = [(cid, i) for cid in pending for i in (1, 2)]
        for (cid, _), result in completed_tasks(jobs, work, self.profile['workers']):
            pair = partial.setdefault(cid, [])
            pair.append(result)
            if len(pair) == 2:
                pair.sort(key=lambda r: r['index'])
                full = self.records[source, cid]['objective']
                record = dict(relabel_trap=relabel_score(full, [r['objective'] for r in pair]), probes=pair)
                self.archive.add('relabel_measurement', dict(source=source, case=cid,
                    seconds=self.relabel_runner.limit, record=record))
                self.relabels[source, cid] = record

    def relabel_trap(self, source, case):
        regret = self.records[source, case]['self_regret']
        if regret is None or regret > 1e-4:
            return None if regret is None else 0.0
        self.measure_relabels(source, [case])
        return self.relabels[source, case]['relabel_trap']

    def difficulty(self, source, case):
        regret = self.records[source, case]['self_regret']
        trap = self.relabel_trap(source, case)
        return dict(relabel_trap=trap, hardness=max(regret, trap) if regret is not None else None)

    def get(self, source, case):
        return self.records.get((source, case))

    def objectives(self, source, cases):
        return [objective(self.records[source, case]) for case in cases]


class CaseBudgetExhausted(ValueError):
    """A tool cannot launch all outstanding cases within the run budget."""


def stage3_measurement_profile(profile, materials):
    seeds = {cid: row['seed'] for cid, row in materials.cases.items()}
    distinct = set(seeds.values())
    return dict(profile, solver_seed=next(iter(distinct)) if len(distinct) == 1 else seeds,
                measurement_protocol='stage3_v1')


class Stage3Ledger(TrainingLedger):
    """One full-budget measurement per source/case, shared by pilot and final scoring."""

    def __init__(self, root, profile, materials, sources, max_case_evals, *, direction='minimize', allow_scientific=False):
        super().__init__(root, stage3_measurement_profile(profile, materials), materials, sources)
        self.execution_policy = dict(allow_scientific=allow_scientific)
        self.runner.stage3 = self.execution_policy
        self.max_case_evals = max_case_evals
        launches = [row for row in self.archive.of('case_launched') if row.get('charged', True)]
        self.case_evals = len(launches)
        self.charged_cases = {(row['source'], row['case']) for row in launches if row['kind'] == 'development'}
        self.direction = direction
        self.diagnostics = {tuple(row['key']): row['record'] for row in self.archive.of('diagnostic_measurement')}

    @property
    def remaining(self):
        return self.max_case_evals - self.case_evals

    def _required_charges(self, sources, cases):
        return sum(key not in self.records and key not in self.charged_cases
                   for key in {(sid, cid) for sid in sources for cid in cases})

    def available(self, sid, cases):
        return self._required_charges([sid], cases) <= self.remaining

    def evaluate(self, sources, cases, *, stop_on_invalid=False):
        cases = list(cases)
        required = self._required_charges(sources, cases)
        if required > self.remaining:
            raise CaseBudgetExhausted(f'{required} new evaluations needed, {self.remaining} available')
        return super().evaluate(sources, cases, stop_on_invalid=stop_on_invalid)

    def _launch(self, source, case, kind, seconds, seed, *, charged=True):
        with self.archive.lock:
            key = (source, case)
            reused_slot = charged and key in self.charged_cases
            charged = charged and not reused_slot
            if charged and self.remaining <= 0:
                raise CaseBudgetExhausted('case evaluation budget exhausted')
            self.archive.add('case_launched', dict(source=source, case=case, kind=kind, seconds=seconds, seed=seed,
                                                 charged=charged, reused_budget_slot=reused_slot))
            if charged:
                self.case_evals += 1
                self.charged_cases.add(key)

    def _run_case(self, runner, source, case, seed, timeout=None):
        request = dict(kind='progress', compact_incumbent_trace=True, strict_observer=True, meter_cpu=True,
                       objective_direction=self.direction, sample_interval_s=0.02,
                       trace_policy=dict(fractions=[0.25, 0.5, 0.75]))
        row = runner.case(source, self.adapter, self.materials.instance(case), seed,
                          total_timeout_s=timeout, research_request=request)
        progress = row.get('progress') or {}
        best = (progress.get('best_observed') or {}).get('objective')
        returned = row.get('objective')
        if (row['valid'] and best is not None and not math.isclose(returned, best, rel_tol=1e-12)
                and (returned > best if self.direction == 'minimize' else returned < best)):
            row.update(valid=False, error='returned solution worse than verified incumbent')
        elif row['valid'] and progress.get('observer_error'):
            row.update(valid=False, error=progress['observer_error'])
        if row['valid'] and progress.get('checkpoints'):
            progress['checkpoints'][-1]['objective'] = row['objective']
        row.pop('solution', None)
        row.pop('trace', None)
        return row

    def _measure(self, source, case):
        seed = self.case_seed(case)
        self._launch(digest(source), case, 'development', self.profile['seconds'], seed)
        return self._run_case(self.runner, source, case, seed)

    def diagnostic(self, sid, case, seconds, seed, timeout):
        key = (sid, case, seconds, seed)
        if seconds == self.profile['seconds'] and seed == self.case_seed(case) and (sid, case) in self.records:
            return self.get(sid, case)
        if key not in self.diagnostics:
            if seconds + 0.25 > timeout:
                raise ValueError('insufficient diagnostic wall time for this solve')
            self._launch(sid, case, 'diagnostic', seconds, seed, charged=False)
            row = self._run_case(Runner(seconds, stage3=self.execution_policy), self.sources.read_source(sid), case, seed, timeout)
            self.archive.add('diagnostic_measurement', dict(key=key, record=row))
            self.diagnostics[key] = row
        return self.diagnostics[key]

    def historical_objectives(self):
        return ((cid, objective(row)) for (_, cid), row in self.records.items())

    def cpu_summary(self):
        development = [r.get('process_cpu_s', r.get('cpu_seconds')) for r in self.records.values()]
        diagnostics = [r.get('process_cpu_s', r.get('cpu_seconds')) for r in self.diagnostics.values()]
        sandbox = [r.get('process_cpu_s') for r in self.archive.of('sandbox_execution')]
        totals = {name: math.fsum(t for t in values if t is not None) for name, values in (
            ('development_cpu_s', development), ('diagnostic_cpu_s', diagnostics), ('sandbox_cpu_s', sandbox))}
        missing = (len(self.archive.of('case_launched')) - len(development) - len(diagnostics) +
                   sum(t is None for t in [*development, *diagnostics, *sandbox]))
        return dict(total_solver_cpu_s=math.fsum(totals.values()), missing_cpu_receipts=missing, **totals)


def objective(row):
    return row['objective'] if row and row['valid'] else None


def convergence(row):
    if row is None:
        return None
    return {k: row.get(k) for k in ('objective', 'valid', 'self_regret', 'solver_elapsed', 'progress', 'error')}
