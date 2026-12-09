"""One shared historical challenge sample; never ranks research actions."""
import copy
import math
import random
import statistics
from pathlib import Path

from .config import file_hash, load_json
from .measurements import SharedMeasurements, observation_key
from .parallel import completed_tasks
from .patch import digest
from .store import Archive, canonical
from .task_tools import _atomic
from .tool_session import TaskPaused
from .relative_baseline import active, prepare_row, denominator, METRIC as RELATIVE_METRIC


METRIC = 'original64_half_historical_challenge_sample_gap_pct_v1'


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('terminal_selection requires count and seed')
    if type(spec.get('count')) is not int or spec['count'] < 1:
        raise ValueError('terminal selection count must be a positive integer')
    if type(spec.get('seed')) is not int or not 0 <= spec['seed'] < 2**32:
        raise ValueError('terminal selection requires an explicit uint32 sampling seed')


class TerminalSelector:
    def __init__(self, engine):
        self.engine = engine
        self.spec = copy.deepcopy(engine.config['terminal_selection'])
        validate_spec(self.spec)
        self.archive = Archive(engine.archive.root / 'terminal_selection')
        self.measurements = engine.shared_measurements or SharedMeasurements(engine.archive.root.parent / 'measurements')

    def _row(self, row):
        if row.get('split') != 'train' or row.get('origin') == 'tsplib':
            raise ValueError('terminal selection accepts adopted training instances only')
        if 'path' in row and file_hash(row['path']) != row['sha256']:
            raise ValueError('terminal selection training instance changed')
        if active(self.engine.config):
            seeds=set(self.engine.frozen_config['evaluation_seed_manifest'].values())
            if len(seeds)!=1:raise ValueError('one explicit common solver seed required')
            row=prepare_row(self.engine,row,seed=next(iter(seeds)),allow_execute=False)
        instance = self.engine.adapter.load(row)
        reference = denominator(instance) if active(self.engine.config) else instance.get('reference', row.get('reference'))
        if isinstance(reference, bool) or not isinstance(reference, (int, float)) or not math.isfinite(reference) or reference <= 0:
            raise ValueError('positive matched training reference required')
        key = digest(canonical(self.engine.adapter.solver_input(instance)))
        if key in getattr(self.engine, '_private_eval_hashes', set()):
            raise ValueError('terminal selection overlaps private development instances')
        return dict(key=key, reference=reference, row=copy.deepcopy(row))

    def snapshot(self):
        e = self.engine
        closed = e.archive.of('round_complete')
        count = len(closed)
        requests = e.archive.of('manual_step_requested')
        if (not count or e.training_epoch != count or
                requests and requests[-1]['target_round'] > count):
            raise ValueError('terminal selection requires a completed round boundary')
        if [r['round'] for r in closed] != list(range(1, count + 1)):
            raise ValueError('completed round sequence changed')
        epochs = e.archive.of('training_epoch')
        if len(epochs) != count:
            raise ValueError('terminal selection requires a completed round boundary')
        original = [self._row(r) for r in e.frozen_config['data_manifest']['train']
                    if r.get('training_group') != 'supplement']
        if not original or (not e.config.get('diagnostic_run') and len(original) != e.config.get('original_count',64)):
            raise ValueError('original64 must be retained for terminal selection')
        original_keys = {r['key'] for r in original}
        pool = {}
        for epoch in epochs:
            artifact = epoch['artifact']
            if file_hash(artifact['path']) != artifact['sha256']:
                raise ValueError('adopted epoch artifact changed')
            saved = load_json(artifact['path'])
            if saved['round'] != epoch['round']:
                raise ValueError('adopted epoch number changed')
            rows = saved['data_manifest']['train']
            for row in rows:
                if row.get('training_group') != 'supplement':
                    continue
                item = self._row(row)
                if item['key'] in original_keys:
                    continue
                if item['key'] in pool and item['reference'] != pool[item['key']]['reference']:
                    raise ValueError('same challenge has conflicting reference values')
                pool.setdefault(item['key'], item)
        if not pool:
            raise ValueError('no distinct adopted supplemental challenges to select on')
        hashes = {r['evaluation_hash'] for r in epochs}
        valid = {r['candidate_id'] for r in e.archive.of('measurement')
                 if r['valid'] and r.get('config_hash') in hashes}
        candidates = []
        seen = set()
        for c in e.archive.of('candidate'):
            if c['candidate_id'] in valid and c['source_hash'] not in seen:
                e.archive.read_source(c['source_hash'])
                candidates.append(copy.deepcopy(c))
                seen.add(c['source_hash'])
        if not candidates:
            raise ValueError('no historically valid complete candidate for terminal selection')
        keys = sorted(pool)
        seed = int(digest(canonical(dict(seed=self.spec['seed'], pool=keys))), 16)
        sampled = random.Random(seed).sample(keys, min(self.spec['count'], len(keys)))
        seeds = set(e.frozen_config['evaluation_seed_manifest'].values())
        if len(seeds) != 1:
            raise ValueError('one explicit common solver seed required')
        rows = original + [pool[k] for k in sampled]
        contract = self.measurements.contract(e)
        if e.config.get('measured_research_loop_v1'):
            contract['active_parallel_cases'] = min(e.workers, len(rows))
        metric=('cvrp_original256_half_historical_challenge_gap_pct_v1' if e.config['task']=='cvrp' else METRIC)
        return dict(protocol='terminal_historical_sample_v1', metric=RELATIVE_METRIC if active(e.config) else metric,
                    rounds=count, candidates=candidates, original=original,
                    pool_keys=keys, sample=[pool[k] for k in sampled],
                    sampling_seed=self.spec['seed'], requested_count=self.spec['count'],
                    solver_seed=next(iter(seeds)), contract=contract,
                    score='0.5*original_mean_relative_score+0.5*sample_mean_relative_score' if active(e.config) else '0.5*original_mean_gap_pct+0.5*sample_mean_gap_pct',
                    population='unique adopted supplemental instances; repeated epochs do not add weight')

    def _execute(self, candidate, rows, snapshot, allow_execute):
        e = self.engine
        source = e.archive.read_source(candidate['source_hash'])
        contract, seed = snapshot['contract'], snapshot['solver_seed']

        def jobs():
            for item in rows:
                if allow_execute and (e.archive.root / 'pause.request').exists():
                    raise TaskPaused('pause requested during terminal selection; repeat --select or --finish')
                yield item

        def work(item):
            # Load in the bounded worker, not an eagerly materialized matrix list.
            checked = self._row(item['row'])
            if (checked['key'], checked['reference']) != (item['key'], item['reference']):
                raise ValueError('frozen terminal selection instance changed')
            instance = e.adapter.load(item['row'])
            binding={k:v for k,v in instance.items() if k!='training_baseline'} if active(e.config) else instance
            key = observation_key(source, binding, seed, contract)
            identity = dict(source_hash=candidate['source_hash'], instance_hash=digest(canonical(instance)),
                            seed=seed, contract=contract)
            if not allow_execute and not any(r['key'] == key for r in self.measurements.archive.of('observation')):
                raise ValueError('terminal selection observation missing; cannot verify frozen export')

            def execute():
                def launched():
                    self.archive.add('execution_start', dict(key=key, source_hash=candidate['source_hash'], instance_key=item['key']))
                    e.ledger.charge('case_runs', 1, purpose='terminal_selection', execution_key=key)
                extra = dict(research_request=dict(kind='trace', trace_policy=e.config.get('trace_policy', {}))) if e.research else {}
                return e.runner.case(source, e.adapter, instance, seed, on_started=launched, **extra)

            if active(e.config):
                def launched_relative():
                    self.archive.add('execution_start',dict(key=key,source_hash=candidate['source_hash'],instance_key=item['key']))
                    e.ledger.charge('case_runs',1,purpose='terminal_selection',execution_key=key)
                record,reused=self.measurements.execute_case(e,source,instance,seed,
                    active_parallel_cases=contract.get('active_parallel_cases',e.workers),on_started=launched_relative)
                key=record['observation_id']
            else:record, reused = self.measurements.obtain(key, identity, execute)
            if not any(r['key'] == key for r in self.archive.of('execution')):
                self.archive.add('execution', dict(key=key, source_hash=candidate['source_hash'],
                                                  reused=reused, record=record))
            objective = record.get('objective')
            valid = bool(record.get('valid')) and isinstance(objective, (int, float)) and math.isfinite(objective) and objective > 0
            return dict(instance_key=item['key'], valid=valid,
                        **{('training_score' if active(e.config) else 'gap_pct'):100 * (objective / item['reference'] - 1) if valid else None},
                        error=record.get('error'), observation_key=key)

        results = {}
        for item, record in completed_tasks(jobs(), work, e.workers):
            results[item['key']] = record
            if e.config.get('console_progress') and (len(results) % 8 == 0 or len(results) == len(rows)):
                print(f'Select {candidate["candidate_id"]} | {len(results)}/{len(rows)} | workers={e.workers}', flush=True)
        return [results[r['key']] for r in rows]

    def select(self, *, allow_execute=True):
        snapshot = self.snapshot()
        identity = digest(canonical(snapshot))
        directory = self.archive.root / identity
        if not allow_execute and not (directory / 'summary.json').is_file():
            raise ValueError('completed terminal selection required to verify export')
        directory.mkdir(exist_ok=True)
        manifest = directory / 'manifest.json'
        if manifest.exists():
            if load_json(manifest) != snapshot:
                raise ValueError('terminal selection manifest changed')
        else:
            _atomic(manifest, canonical(snapshot))
        scores = []
        relative=active(self.engine.config)
        score_field='training_score' if relative else 'gap_pct'
        original_count = len(snapshot['original'])
        rows = snapshot['original'] + snapshot['sample']
        for candidate in snapshot['candidates']:
            records = self._execute(candidate, rows, snapshot, allow_execute)
            valid = all(r['valid'] for r in records)
            original = statistics.fmean(r[score_field] for r in records[:original_count]) if valid else None
            challenge = statistics.fmean(r[score_field] for r in records[original_count:]) if valid else None
            scores.append(dict(candidate_id=candidate['candidate_id'], source_hash=candidate['source_hash'],
                               valid=valid, original_gap_pct=original, challenge_sample_gap_pct=challenge,
                               score=(original + challenge) / 2 if valid else None,
                               sample_ids=[r['key'] for r in snapshot['sample']], cases=records))
        if relative:
            for value in scores:
                value['original_training_score']=value.pop('original_gap_pct')
                value['challenge_sample_training_score']=value.pop('challenge_sample_gap_pct')
        eligible = [r for r in scores if r['valid']]
        if not eligible:
            _atomic(directory / 'failed_scores.json', canonical(scores))
            raise RuntimeError('no valid candidate on the common selection sample; no baseline substituted')
        # Stable input order breaks exact ties in favor of the earliest source.
        best = min(eligible, key=lambda r: r['score'])
        candidate = next(c for c in snapshot['candidates'] if c['source_hash'] == best['source_hash'])
        winner = dict(candidate, fitness=best['score'], eligibility=True,
                      fitness_scope='terminal common sample; not current-round fitness',
                      selection_score=best['score'], selection_metric=snapshot['metric'])
        if relative:winner.update(original_training_score=best['original_training_score'],challenge_sample_training_score=best['challenge_sample_training_score'])
        else:winner.update(original_gap_pct=best['original_gap_pct'],challenge_sample_gap_pct=best['challenge_sample_gap_pct'])
        result = dict(identity=identity, rounds=snapshot['rounds'], winner=winner, scores=scores,
                      metric=snapshot['metric'], pool_count=len(snapshot['pool_keys']), sample_count=len(snapshot['sample']),
                      original_count=original_count, manifest=str(manifest.resolve()),
                      summary=str((directory / 'summary.json').resolve()),
                      scope='training archive sample estimate; not TSPLIB or a full-population optimum certificate')
        result_path = directory / 'summary.json'
        if result_path.exists() and load_json(result_path) != result:
            raise ValueError('terminal selection result changed')
        if not result_path.exists():
            _atomic(result_path, canonical(result))
            self.archive.add('selection_complete', dict(identity=identity, summary=str(result_path.resolve())))
        return result
