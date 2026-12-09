"""Read and summarize a Stage-3 suite without starting or changing runs."""

import argparse
import json
from pathlib import Path

from .round_benchmark import load_snapshot_result
from .store import Archive


BUCKETS = ('<200', '200-499', '500-999', '>=1000')
TSP_FINAL_REFERENCE = '01_ours_s2025'
STATUSES = dict(pending='待跑', running='运行中', locked='训练已锁定', complete='完成',
                external_invalid='外测有非法解', failed='失败', interrupted='已中断', validated='预检通过')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def read_arm(folder, checkpoint=None):
    checkpoint = checkpoint or {}
    training = Archive(folder / 'training', read_only=True)
    rounds = training.of('stage3_round')
    deliveries = training.of('stage3_delivery')
    delivery = deliveries[-1] if deliveries else {}
    sid = delivery.get('source_id')
    status = checkpoint.get('status', 'pending')
    if status not in ('running', 'failed', 'interrupted'):
        status = 'pending'
    external_path = folder / 'external' / 'summary.json'
    external, cases = {}, {}
    if sid and delivery['status'] == 'locked':
        status = 'locked' if status not in ('running', 'failed', 'interrupted') else status
        external = read_json(external_path)
        profile = training.of('stage3_identity')[0]['profile']
        if external:
            if (external['source_id'], external['count'], external['evaluation_seed'],
                external['seconds'], external['workers']) != (sid, 60, 2025, 60, profile['workers']):
                raise ValueError('External summary does not match the locked solver or TSPLIB60 protocol')
            if 'search_seed' in external and external['search_seed'] != profile['seed']:
                raise ValueError('External summary search seed differs from the locked run')
            measured = load_snapshot_result(folder / 'external' / 'by_source' / sid)
            cases = {row['instance_id']: row for row in measured['cases']}
            if (measured['evaluation_metric'] != 'tsplib_original_distance_v1'
                    or len(measured['cases']) != 60 or len(cases) != 60
                    or any(row['seed'] != 2025 for row in cases.values())):
                raise ValueError('TSPLIB60 case receipts do not match the external protocol')
            status = 'complete' if all(row['valid'] for row in cases.values()) else 'external_invalid'
        elif delivery.get('dry_run'):
            check = read_json(folder / 'summary.json').get('external', {})
            if check.get('status') == 'validated_only' and check.get('count') == 60:
                status = 'validated'
    points = delivery.get('convergence', [])
    if not points:
        points = [r['data']['budget_point'] for r in training.records
                  if r['kind'] in ('stage3_initial', 'stage3_legacy_initial', 'stage3_round')
                  and 'budget_point' in r['data']]
    budget = delivery.get('budget') or {}
    last = points[-1] if points else {}
    wall = last.get('wall_s')
    inherited = (delivery or {}).get('init_from')
    if not inherited:
        inherited = (training.of('stage3_identity') or [{}])[0].get('init_from')
    if external and training.records:
        start = checkpoint.get('started_at') or training.records[0]['time']
        wall = max(0.0, external_path.stat().st_mtime - start) + (inherited or {}).get('prior_wall_s', 0.0)
    ranking = next((row for row in delivery.get('ranking', []) if row['source_id'] == sid), {})
    initial_pool = training.of('stage3_initial_pool')
    initial = sum(row['source_id'] is not None for row in initial_pool[0]) if initial_pool else (
        len(training.of('stage3_legacy_initial'))
        + sum(row.get('entry') is not None for row in training.of('stage3_initial')))
    return dict(status=status, source_id=sid, round_count=len(rounds), rounds=rounds, points=points,
                initial_admissions=initial, admissions=sum(row.get('entry') is not None for row in rounds),
                billed_tokens=budget.get('charged_tokens', last.get('billed_tokens')),
                case_evals=budget.get('case_evals', last.get('case_evals')),
                cpu_s=budget.get('total_solver_cpu_s', last.get('total_solver_cpu_s')),
                wall_s=wall, source_lines=ranking.get('source_lines'), external=external, cases=cases,
                init_from=inherited, scorer=delivery.get('scorer', last.get('scorer')),
                error=checkpoint.get('error') if status in ('failed', 'interrupted') else None)


def arm_folder(root, name, reuse_ours=None):
    if reuse_ours and name in ('01_ours_v4', TSP_FINAL_REFERENCE):
        return Path(reuse_ours)
    return root / name


def read_suite(root, checkpoints, *, reuse_ours=None):
    arms = {}
    for name, state in checkpoints.items():
        try:
            arms[name] = read_arm(arm_folder(root, name, reuse_ours), state)
        except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
            arms[name] = dict(status='failed', error=f'{type(error).__name__}: {error}')
    return arms


def paired_counts(cases, reference):
    if not cases or cases.keys() != reference.keys():
        return None
    wins = ties = losses = 0
    for cid, row in cases.items():
        parent = reference[cid]
        if not row['valid'] or not parent['valid'] or row['reference'] != parent['reference']:
            return None
        wins += row['objective'] < parent['objective']
        ties += row['objective'] == parent['objective']
        losses += row['objective'] > parent['objective']
    return wins, ties, losses


def text_value(value, fmt='g'):
    return '-' if value is None else format(value, fmt)


def short_text(value, limit=200):
    return ' '.join(str(value).split())[:limit]


def render(arms):
    final = TSP_FINAL_REFERENCE in arms
    reference_name = TSP_FINAL_REFERENCE if final else '01_ours_v4' if '01_ours_v4' in arms else '01_ours'
    if final:
        fresh = [row for name, row in arms.items() if name != reference_name]
        completed = sum(row['status'] == 'complete' for row in fresh)
        title = f'Stage-3 v4 TSP 封存 | 新跑完成 {completed}/{len(fresh)} | 01 只读复用'
    else:
        title = 'Stage-3 单臂结果' if len(arms) == 1 else f'Stage-3 单种子 {len(arms)} 组对照'
    lines = [title,
             '组别 | 状态 | 轮 | 入池(起步/进化) | 实扣词元 | 训练题次 | 训练求解CPU秒 | 墙钟秒 | 全60 | <200 | 200-499 | 500-999 | >=1000 | 源码行',
             '差距列单位为百分比。墙钟从本组首次开始计，已完成组含外测与中断间隔。']
    if final:
        lines.append('01 行保留原运行开销，本套件不再支出。外测统一为 TSPLIB60，每题60秒，评估种子2025。')
    for name, row in arms.items():
        external = row.get('external', {})
        gaps = [external.get('mean_gap_pct')] + [external.get('by_city_count', {}).get(k, {}).get('mean_gap_pct')
                                               for k in BUCKETS]
        admissions = '/'.join(text_value(row.get(k), 'd') for k in ('initial_admissions', 'admissions'))
        lines.append(' | '.join([name, STATUSES[row['status']], text_value(row.get('round_count'), 'd'), admissions,
                                text_value(row.get('billed_tokens'), 'd'), text_value(row.get('case_evals'), 'd'),
                                text_value(row.get('cpu_s'), '.1f'), text_value(row.get('wall_s'), '.1f'),
                                *(text_value(gap, '.6f') for gap in gaps), text_value(row.get('source_lines'), 'd')]))
    reference = arms.get(reference_name, {}).get('cases', {})
    lines += ['', f'同题对比 {reference_name} | 胜/平/负']
    for name, row in arms.items():
        if name != reference_name:
            counts = paired_counts(row.get('cases', {}), reference)
            lines.append(f'{name} | ' + ('/'.join(map(str, counts)) if counts else '-'))
    lines += ['', '训练预算节点 | 实扣词元/题次/求解CPU秒/墙钟秒/开发分']
    for name, row in arms.items():
        points = row.get('points', [])
        fields = ('billed_tokens', 'case_evals', 'total_solver_cpu_s', 'wall_s', 'best_dev_score')
        indices = sorted({0, len(points) // 2, len(points) - 1}) if points else []
        values = ['/'.join(text_value(points[i].get(k), '.6g') for k in fields) for i in indices]
        lines.append(f'{name} | ' + ' -> '.join(values or ['-']))
    focus = arms.get(reference_name) or (next(iter(arms.values())) if len(arms) == 1 else {})
    lines += ['', '逐轮提交 | 主亲本 | 候选 | 宿主结论']
    if focus.get('init_from'):
        initial = focus['init_from']
        lines.append(f"复用起步 | {initial['charged_case_evals']} 题次 | {initial['billed_tokens']} 词元"
                     f" | {initial['total_solver_cpu_s']:.1f} CPU 秒")
    for row in focus.get('rounds', []):
        parent = (row.get('parent') or '-')[:8]
        entry = row.get('entry')
        attempt = row.get('attempt')
        if attempt:
            candidate = (attempt['source_id'] or '-')[:8]
            detail = f"{attempt['validation']} | {short_text(row['reason'])}"
        else:
            candidate = entry['source_id'][:8] if entry else '-'
            detail = short_text(entry['design_blueprint'], 320) if entry else '未入池'
        lines.append(f"R{row['round']} | {parent} | {candidate} | {detail}")
    errors = [f"{name} | {short_text(row['error'])}" for name, row in arms.items() if row.get('error')]
    if errors:
        lines += ['', '检查点错误', *errors]
    limit = 100 if final else 120
    if len(lines) > limit:
        lines = lines[:limit - 1] + ['其余轮次见各组 training/facts.jsonl。']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    from .run_stage3_suite import DEFAULT_SUITE, TSP_FINAL_SUITE, suite_arms

    parser = argparse.ArgumentParser(description=__doc__)
    location = parser.add_mutually_exclusive_group()
    location.add_argument('--suite-dir', type=Path, default=DEFAULT_SUITE)
    location.add_argument('--run-dir', type=Path)
    args = parser.parse_args(argv)
    if args.run_dir is not None:
        print(render({args.run_dir.name: read_arm(args.run_dir)}), end='')
        return
    progress = read_json(args.suite_dir / 'suite_progress.json')
    saved = progress.get('arms', {})
    config = progress.get('config', {})
    final = config.get('tsp_final', args.suite_dir.name == TSP_FINAL_SUITE.name)
    arm_names = suite_arms(final, config.get('init_from'))
    arms = read_suite(args.suite_dir, {name: saved.get(name, {}) for name in arm_names},
                      reuse_ours=config.get('reuse_ours'))
    print(render(arms), end='')


if __name__ == '__main__':
    main()
