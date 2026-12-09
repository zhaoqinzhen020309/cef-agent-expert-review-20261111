"""Render and independently recheck retained backend-validation evidence."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
folder=Path(sys.argv[1])
summary=json.loads((folder/'combined_summary.json').read_text(encoding='utf-8'))
freeze=json.loads((folder/'freeze.json').read_text(encoding='utf-8'))
records={(r['mode'],r['id']):r for r in summary['records']}
checked=0
for row in freeze['instances']:
    for mode in ('original','unrounded'):
        record=records[mode,row['id']]
        if not record['accepted_reference']:continue
        base=folder/'retry_with_independent_feasible_start'/mode/row['id']
        if not (base/'certified.json').is_file():base=folder/mode/row['id']
        proof=json.loads((base/'certified.json').read_text(encoding='utf-8'))
        binding=row['source']['original_matrix'] if mode=='original' else row
        assert hashlib.sha256(Path(binding['path']).read_bytes()).hexdigest()==binding['sha256']
        with np.load(binding['path'],allow_pickle=False) as z:d=z['distance_matrix']
        tour=proof['solution'];assert sorted(tour)==list(range(len(d)))
        cost=math.fsum(float(d[tour[i],tour[(i+1)%len(d)]]) for i in range(len(d)))
        assert abs(cost-record['objective'])<1e-7
        gap=100*(cost/proof['lower_bound']-1)
        assert gap<=.00001+1e-8
        assert abs(gap-proof['bound_gap_pct'])<1e-7
        checked+=1
lines=['# SCIP 对 TSPLIB29 的独立核验','',
       '本报告只验证参考后端。未调用模型，未改变训练、候选选择或既有 TSPLIB 主汇报口径。','',
       '原始整数距离可以与冻结标准答案逐题核对；未取整距离的最优值是另一个问题，不能要求等于整数参考。','',
       '第一轮每题120秒；未完成项保留原记录，第二轮保留已产生的子圈约束、使用仅根据距离构造的最近邻+2-opt合法起始路径，每题300秒。没有向求解器传入标准答案或标准路径。', '',
       '所有“通过”结果均经过现有 certify 检查；报告又独立重算路径、长度和数值界差。上下界属于数值求解，不是精确算术证明。','',
       '| 实例 | 原标准答案 | SCIP原始距离结果 | 与标准一致 | 参考验收 | SCIP未取整结果 | 未取整参考验收 |',
       '|---|---:|---:|---|---|---:|---|']
for row in freeze['instances']:
    a=records['original',row['id']];b=records['unrounded',row['id']]
    show=lambda value:'未取得' if value is None else f'{value:.9f}'
    lines.append(f"| {row['id']} | {row['reference']:g} | {show(a['objective'])} | {'是' if a['matches_original_reference'] else '否/尚未完成'} | {'通过' if a['accepted_reference'] else '未通过'} | {show(b['objective'])} | {'通过' if b['accepted_reference'] else '未通过'} |")
lines+=['','计数：```'+json.dumps(summary['counts'],ensure_ascii=False)+'```','',f'独立复核通过 {checked} 份已验收参考结果。','',
        '证据：freeze.json、distance_audit.json、results.jsonl、summary.json、retry_with_independent_feasible_start/、combined_summary.json、comparison.csv。所有未完成的首轮记录保留。']
if all(records['unrounded',row['id']]['accepted_reference'] for row in freeze['instances']):
    floor=sum(100*(records['unrounded',row['id']]['objective']/row['reference']-1) for row in freeze['instances'])/29
    lines+=['',f'补充：全部未取整参考路径对冻结原整数参考计算的平均百分比为 {floor:.12f}%。这是参考路径在既定汇报口径下的分数；近似最优性来自保留的数值界。']
(folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
print(json.dumps(summary['counts']));print('independently_verified',checked);print(folder/'REPORT.md')
