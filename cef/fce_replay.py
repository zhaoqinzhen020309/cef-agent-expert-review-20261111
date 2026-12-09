"""Training-only read-only replay and an explicit fork of the legacy R3 checkpoint."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .fce_measurements import objective
from .fce_rules import antithesis, select_elites
from .store import Archive, canonical, digest
from .task_tools import _atomic


class RoundThree:
    def __init__(self, root):
        self.root = Path(root)
        profile = json.loads((self.root / 'fce_manifest.json').read_text(encoding='utf-8'))['profile']
        self.min_losses = profile['anti_losses']
        self.training = Archive(self.root / 'training', read_only=True)
        records = [r for r in self.training.records if r['kind'] == 'round'][:4]
        if [r['data']['round'] for r in records] != list(range(4)):
            raise ValueError('fork requires completed rounds 0 through 3')
        rounds = [r['data'] for r in records]
        boundary = records[-1]
        self.training_records = self.training.records[:boundary['seq'] + 1]
        self.measurements = [r for r in Archive(self.root / 'measurements', read_only=True).records
                             if r['time'] <= boundary['time']]
        self.board, self.seed = rounds[-1]['board'], rounds[0]['champion']
        self.elites = []
        self.stagnation = {}
        self.last_draft = None
        self.historical_opponents = []
        for row in rounds[1:]:
            admitted = [x['source_id'] for x in row['candidate_outcomes']
                        if x['formal_accepted'] and x['source_id'] not in self.elites]
            parent = row['parent']
            self.stagnation[parent] = 0 if admitted else self.stagnation.get(parent, 0) + 1
            if row['round'] == 3:
                self.historical_opponents = list(self.elites)
                self.last_draft = next((x['source_id'] for x in row['candidate_outcomes']
                                        if x['formal_accepted']), None)
            self.elites.extend(dict.fromkeys(admitted))
        self.witness = rounds[-1].get('counterexample')
        if not self.elites or len(self.board) != 64 or len(set(self.board)) != 64:
            raise ValueError('R3 fork requires a complete 64-case board and admitted solvers')
        self.lengths = {(r['data']['source'], r['data']['case']): objective(r['data']['record'])
                        for r in self.measurements if r['kind'] == 'measurement'}

    def replay(self):
        sources = [self.seed, *self.elites]
        coverage = {sid: sum(self.lengths.get((sid, cid)) is not None for cid in self.board) for sid in sources}
        common = [cid for cid in self.board if all(self.lengths.get((sid, cid)) is not None for sid in sources)]
        seed = [self.lengths[self.seed, cid] for cid in common]
        selection = select_elites({sid: [self.lengths[sid, cid] for cid in common] for sid in self.elites},
                                  seed, self.stagnation) if common else None
        return dict(board_size=len(self.board), coverage=coverage, common_cases=len(common),
                    full_board=len(common) == len(self.board), selection=selection,
                    counterexample=self.replay_counterexample())

    def replay_counterexample(self):
        if not self.last_draft or not self.witness or self.witness['origin'] != 'external':
            return None
        cases = self.witness['cases']
        if not self.historical_opponents:
            return None
        draft = [self.lengths.get((self.last_draft, cid)) for cid in cases]
        refs = {sid: [self.lengths.get((sid, cid)) for cid in cases] for sid in self.historical_opponents}
        return dict(antithesis(draft, refs, len(cases), self.min_losses), cases=cases)

    def clone(self, target, identity):
        with TemporaryDirectory(prefix='.fce_r3_', dir=target.parent) as work:
            staged = Path(work) / 'run'
            coordinates = staged / 'coordinates'
            coordinates.mkdir(parents=True)
            sources = {self.seed, *self.elites}
            for event in self.training_records:
                if event['kind'] == 'synthetic_case':
                    row = event['data']
                    shutil.copy2(self.root / 'coordinates' / (row['id'] + '.npy'), coordinates)
                    sources.add(row['generator'])
                if event['kind'] == 'round':
                    sources.update(event['data']['candidates'])
            for number in range(4):
                relative = Path('rounds') / f'{number:02}'
                for f in (self.root / relative).glob('*/research/facts.jsonl'):
                    sources.update(Archive(f.parent, read_only=True).of('registered_solver'))
                shutil.copytree(self.root / relative, staged / relative)
            source_dir = staged / 'training' / 'sources'
            source_dir.mkdir(parents=True)
            for sid in sources:
                # read_source verifies the historical bytes against their ID.
                _atomic(source_dir / (sid + '.py'), self.training.read_source(sid))
            for name, rows in [('training', self.training_records), ('measurements', self.measurements)]:
                _atomic(staged / name / 'facts.jsonl', ''.join(
                    canonical(dict(row, seq=index)) + '\n' for index, row in enumerate(rows)))
            _atomic(staged / 'fork_origin.json', canonical(dict(
                round=3, source=self.root.name, training_sha256=digest(canonical(self.training_records)),
                elites=self.elites, stagnation_count=self.stagnation)))
            _atomic(staged / 'fce_manifest.json', canonical(identity))
            staged.rename(target)


def reuse_external_cache(parent, root, sources):
    # Called only after training. No metric or external receipt participates in ranking.
    folder = root / 'external' / 'by_source'
    folder.mkdir(parents=True, exist_ok=True)
    for sid in sources:
        previous = parent / 'external' / 'by_source' / sid
        target = folder / sid
        if not target.exists() and (previous / 'summary.json').is_file():
            with TemporaryDirectory(prefix='.fce_external_', dir=folder) as work:
                staged = Path(work) / 'source'
                shutil.copytree(previous, staged)
                staged.rename(target)
