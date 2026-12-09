from pathlib import Path

import pytest

from cef.store import Archive, canonical
from runCEFFCE_TSP import DEFAULT_PROFILE


def test_extension_resumes_rounds_and_reuses_external_cache(tmp_path, monkeypatch):
    import runCEFFCE_TSP as original
    import runCEFFCEExtend_TSP as extend

    monkeypatch.setattr(original, 'OUTPUT', tmp_path.resolve())
    parent = tmp_path / 'parent'
    seed = original.SEED_PATH.read_text(encoding='utf-8')
    binding = extend.frozen_identity(seed)
    archive = Archive(parent / 'training')
    for index in range(5):
        archive.add('round', {'round': index, 'champion': 'sid', 'candidates': []})
    for name in ('rounds', 'coordinates', 'measurements', 'external/by_source'):
        (parent / name).mkdir(parents=True)
    (parent / 'external/by_source/cached.txt').write_text('cached', encoding='utf-8')
    (parent / 'external/summary.json').write_text('{"valid": true}', encoding='utf-8')
    manifest = parent / 'fce_manifest.json'
    manifest.write_text(canonical(binding), encoding='utf-8')
    measured = []

    class FakeEngine:
        def __init__(self, root, profile, seed_source):
            self.root, self.profile = root, profile
            self.archive = Archive(root / 'training')
            assert profile == dict(DEFAULT_PROFILE, rounds=8, workers=8)
            assert seed_source == seed

        def step(self, number):
            measured.append(number)
            if measured == [5, 6]:
                raise InterruptedError('test pause')
            self.archive.add('round', {'round': number, 'champion': 'sid', 'candidates': []})

    def benchmark(engine, test):
        assert len(engine.archive.of('round')) == 9
        assert (engine.root / 'external/by_source/cached.txt').read_text(encoding='utf-8') == 'cached'
        assert not (engine.root / 'external/summary.json').exists()
        return True

    monkeypatch.setattr(extend, 'FCE', FakeEngine)
    monkeypatch.setattr(extend, 'test_binding', lambda profile: None)
    monkeypatch.setattr(extend, 'benchmark', benchmark)
    monkeypatch.setattr(extend, 'load_env', lambda path: None)
    args = ['--from-run', str(parent), '--workers', '8']
    assert extend.main([*args, '--dry-run']) == 0
    fork = parent.with_name('parent_r05_r08')
    assert not fork.exists()
    with pytest.raises(InterruptedError, match='test pause'):
        extend.main(args)
    assert extend.main(args) == 0
    assert measured == [5, 6, 6, 7, 8]
    assert len(Archive(parent / 'training', read_only=True).of('round')) == 5
    assert manifest.read_text(encoding='utf-8') == canonical(binding)
    assert (parent / 'external/summary.json').read_text(encoding='utf-8') == '{"valid": true}'
