"""Read stored evaluations only; no solver run and no model call."""
import csv,json,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
old=ROOT/'experiments/cef_manual_rounds/tsp_s2025_20261110_004744_291083/starting_solver_tsplib29_unrounded_20261111_102715_190307'
new=ROOT/'experiments/cef_manual_rounds/continued_s2025_20261111/round_benchmarks/001'
baseline={r['instance_id']:r for line in (old/'results.jsonl').read_text(encoding='utf-8').splitlines() if (r:=json.loads(line))}
rows=[]
for path in new.glob('*_0.json'):
    b=json.loads(path.read_text(encoding='utf-8'));a=baseline[b['instance_id']]
    assert a['valid'] and b['valid'] and a['seed']==b['seed']
    rows.append(dict(instance=b['instance_id'],baseline_gap_pct=a['gap_pct'],
        round1_gap_pct=b['gap_pct'],difference_percentage_points=b['gap_pct']-a['gap_pct']))
rows.sort(key=lambda r:r['instance'])
assert len(rows)==29
assert abs(sum(r['round1_gap_pct'] for r in rows)/29-0.20095483183801066)<1e-12
assert abs(sum(r['baseline_gap_pct'] for r in rows)/29-0.20560571339134665)<1e-12
with (ROOT/'acceptance/expert_round1_comparison_20261111.csv').open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
lines=['','## 24. 附表：起点与第1轮的29题成绩（只读保存结果）','',
    '以下均使用本文旧口径，单位为百分数；差值单位为百分点，负差值表示第1轮更好。保留负gap。没有重跑求解或把结果交给研究Agent。','',
    '| 实例 | 起点gap (%) | 第1轮gap (%) | 第1轮减起点（百分点） |',
    '|---|---:|---:|---:|']
for r in rows:lines.append(f"| {r['instance']} | {r['baseline_gap_pct']:.9f} | {r['round1_gap_pct']:.9f} | {r['difference_percentage_points']:+.9f} |")
better=sum(r['difference_percentage_points'] < -1e-9 for r in rows)
worse=sum(r['difference_percentage_points'] > 1e-9 for r in rows)
lines.extend(['',f'按1e-9个百分点容差计：改善{better}题，退步{worse}题，基本持平{29-better-worse}题。这是固定种子下一次路径结果的比较，不是多次搜索显著性检验。',''])
doc=ROOT/'docs/CEF_项目与当前实验_专家分析说明_20261111.md'
text=doc.read_text(encoding='utf-8');assert '## 24.' not in text
doc.write_text(text+'\n'.join(lines),encoding='utf-8',newline='\n')
print('Compared29; better',better,'worse',worse,'tied',29-better-worse)
