import json

import numpy as np
import pytest

from cef.task_experiments import TaskExperiments
from cef.tasks import TaskAdapter
from cef.tool_agents import _run, _training_materials
from test_cef_measured_loop import fixture
from test_cef_tool_agents import NativeFake


def test_training_and_paired_probes_share_exact_matrix_references(tmp_path):
    engine, tools, _, _ = fixture(tmp_path)
    engine.workers = 4
    engine.runner.limit = 4
    engine.rows = []
    rng = np.random.default_rng(2025)
    objectives = {}
    matrix_bytes = 0
    adapter = TaskAdapter('tsp')
    for i in range(4):
        case_id = f'probe_{i}'
        points = rng.random((1000, 2))
        matrix = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        if i == 0:
            original = matrix
        matrix_bytes += len(json.dumps(matrix.tolist()))
        objectives[case_id] = adapter.objective({'distance_matrix':matrix}, list(range(1000)))
        path = tmp_path / f'{case_id}.npz'
        np.savez(path, coordinates=points, distance_matrix=matrix)
        engine.rows.append(dict(id=case_id, split='train', path=str(path), reference=500.))
        engine.config['evaluation_seed_manifest'][case_id] = 2025
    materials = _training_materials(engine)
    model = NativeFake([('submit_candidate', dict(content='{}'))])
    _run(engine, model, 'planner', {}, tools.root, materials, lambda path:dict(accepted=True,value={}), {})
    bound = tools.root / 'bound_materials.json'
    assert bound.stat().st_size < 300_000
    tools.artifacts.update(json.loads(bound.read_bytes()))
    row = tools._analysis_training_cases({'training_instance_ids': ['probe_0']})[0]
    np.testing.assert_array_equal(np.asarray(row['instance']['distance_matrix']).view('uint64'), original.view('uint64'))
    source = ('def solve(instance, time_limit_s, seed, *, observer=None, initial_solution=None):\n'
              '    tour = list(range(len(instance["distance_matrix"])))\n'
              '    print("x" * 1000000)\n'
              '    if observer:\n'
              '        for i in range(40): observer(tour[i:] + tour[:i])\n'
              '    return {"solution": tour}\n')
    tools._write('a.py', source)
    tools._write('b.py', source + '# independent source\n')
    comparison = TaskExperiments(engine, tools).compare('a.py', 'b.py', [r['id'] for r in engine.rows],
        'same fixed tour', time_limit_s=engine.runner.limit, record_progress=True)
    probe_sizes=[]
    for identifier in comparison['evidence_ids']:
        path = tools.results / identifier.split(':', 1)[1]
        summary = json.loads(path.read_text(encoding='utf-8'))
        assert path.stat().st_size < 300_000
        assert summary['result_count'] == 4 and 'cases' not in summary
        _, content = tools._material(identifier)
        records = json.loads(content)['cases']
        assert len(records) == 4 and all(r['valid'] and r['objective'] == objectives[r['id']] for r in records), records
        assert all(r['ipc_timing']['result_write_s'] >= 0 and r['solver_wall_sec'] >= 0 for r in records)
        probe_sizes.append((path.stat().st_size, path.with_suffix('.jsonl').stat().st_size))
    task_bytes=sum(p.stat().st_size for p in tools.root.rglob('*') if p.is_file())
    print(f'Matrix JSON alone: {matrix_bytes} B | bound: {bound.stat().st_size} B | probes: {probe_sizes} B | task: {task_bytes} B')
    journal = path.with_suffix('.jsonl')
    journal.write_bytes(journal.read_bytes().replace(b'"valid": true', b'"valid": false', 1))
    with pytest.raises(ValueError, match='journal identity changed'):
        tools._material(identifier)
