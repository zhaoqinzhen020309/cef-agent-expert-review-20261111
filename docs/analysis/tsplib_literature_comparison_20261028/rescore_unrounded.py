"""Rescore the 58 saved tours; no solver execution, no model, no evaluator edits."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = ROOT / 'diagnostics/pab_tsplib29_time_comparison_20261028'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    manifest = read(RUN / 'manifest.json')
    protected = [RUN / 'before_results.jsonl', RUN / 'after_results.jsonl', RUN / 'best_solver_extended54.py']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
    old = {r['instance_id']: r for r in map(json.loads, (RUN / 'before_results.jsonl').read_text(encoding='utf-8').splitlines())}
    new = {r['instance_id']: r for r in map(json.loads, (RUN / 'after_results.jsonl').read_text(encoding='utf-8').splitlines())}
    previous = {(r['version'], r['instance_id']): r for r in read(OUT / 'metric_audit.json')['instances']}
    table = []
    for case in manifest['cases']:
        raw = ROOT / 'data/raw/tsplib' / (case['id'] + '.tsp')
        text = raw.read_text(encoding='utf-8')
        assert 'EUC_2D' in text
        coords = {}
        for line in text.split('NODE_COORD_SECTION', 1)[1].splitlines():
            values = line.split()
            if values and values[0] != 'EOF':
                coords[int(values[0])-1] = tuple(map(float, values[1:3]))
        row = dict(instance_id=case['id'], cities=len(coords), reference_integer=case['reference'])
        for version, results in [('before', old), ('after', new)]:
            record = results[case['id']]
            route = record['solution']
            assert record['valid'] and record['seed'] == 2025
            assert sorted(route) == list(range(len(coords)))
            length = math.fsum(math.hypot(coords[route[i]][0]-coords[route[(i+1)%len(route)]][0],
                                          coords[route[i]][1]-coords[route[(i+1)%len(route)]][1])
                               for i in range(len(route)))
            gap = 100 * (length / case['reference'] - 1)
            assert abs(length - previous[(version, case['id'])]['continuous_length']) < 1e-7
            assert abs(gap - previous[(version, case['id'])]['continuous_over_integer_reference_pct']) < 1e-9
            row[f'{version}_unrounded_length'] = length
            row[f'{version}_continuous_over_integer_reference_pct'] = gap
            row[f'{version}_original_solve_seconds'] = record['elapsed']
        table.append(row)
    summary = dict(count=29, saved_routes_rescored=58, seed=2025, solver_executions=0, model_calls=0,
                   before_mean_continuous_over_integer_reference_pct=statistics.fmean(r['before_continuous_over_integer_reference_pct'] for r in table),
                   after_mean_continuous_over_integer_reference_pct=statistics.fmean(r['after_continuous_over_integer_reference_pct'] for r in table),
                   negative_before=sum(r['before_continuous_over_integer_reference_pct'] < 0 for r in table),
                   negative_after=sum(r['after_continuous_over_integer_reference_pct'] < 0 for r in table),
                   unchanged_input_hashes=all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items()),
                   reference_note='Unrounded Euclidean closed-tour length divided by the unchanged TSPLIB integer reference. This is a mixed-reference comparison, not a certified continuous-optimum gap or a continuous-distance solver rerun.')
    assert summary['unchanged_input_hashes']
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in manifest['protected'].items())
    with (OUT / 'unrounded_comparison.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(dict(summary=summary, instances=table, input_hashes=hashes), f, ensure_ascii=False, indent=2)
    with (OUT / 'unrounded_comparison.csv').open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = ['# 未取整欧氏距离：已有TSPLIB29路径重算', '',
             '固定求解种子2025，不调用模型、不重新运行求解器。修改时间前后共58条原始路径，均重新从坐标计算完整闭环长度。', '',
             '计算式：`100 * (未取整欧氏闭环长度 / 原整数参考长度 - 1)`。原参考值保持不变，负值保留；这不是以未取整问题的真实最优值为分母的标准最优gap，负数不表示超过整数问题最优解。也不等于算法使用未取整距离重新搜索的成绩。', '',
             f"改时间前均值：**{summary['before_mean_continuous_over_integer_reference_pct']:.9f}%**；改时间后均值：**{summary['after_mean_continuous_over_integer_reference_pct']:.9f}%**。", '',
             '| 实例 | 城市数 | 原参考值 | 改时间前未取整长度 | 改时间后未取整长度 | 改时间前重算gap(%) | 改时间后重算gap(%) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['instance_id']} | {r['cities']} | {r['reference_integer']:.0f} | {r['before_unrounded_length']:.6f} | {r['after_unrounded_length']:.6f} | {r['before_continuous_over_integer_reference_pct']:.6f} | {r['after_continuous_over_integer_reference_pct']:.6f} |")
    lines += ['', '均值为29题重算gap的算术平均，不是总长度之比。路径、原计分记录、算法与运行入口哈希未改变；只生成本重算报告与CSV/JSON。']
    with (OUT / 'UNROUNDED_RESULTS.md').open('x', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines)+'\n')
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('\n'.join(lines[8:]))


if __name__ == '__main__':
    main()
