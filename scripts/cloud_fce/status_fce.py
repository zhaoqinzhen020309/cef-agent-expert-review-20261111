"""Read the latest FCE progress without importing the experiment runtime."""

import argparse
import json
from pathlib import Path
import re


PROJECT = Path(__file__).resolve().parent
STAMP = re.compile(r'\d{8}_\d{6}_\d{6}')
STAGE = re.compile(r'Round (\d+) \| (cold|thesis|antithesis|synthesis|frontier) \|')
STEP = re.compile(r'Step ([0-5]) \|')
CASE_FILE = re.compile(r'.+_\d+\.json$')


def records(path, kinds, *, contains=b''):
    flags = tuple(b'"kind": "' + kind.encode('ascii') + b'"' for kind in kinds)
    try:
        with path.open('rb') as stream:
            for line in stream:
                if contains in line and any(flag in line for flag in flags):
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if record['kind'] in kinds:
                        yield record
    except FileNotFoundError:
        return


def tail(path):
    if not path.is_file():
        return ''
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        stream.seek(max(0, size - 65_536))
        return stream.read().decode('utf-8', 'replace')


def latest(folder):
    if not folder.is_dir():
        return None
    runs = [p for p in folder.iterdir() if p.is_dir() and (p / 'fce_manifest.json').is_file()]
    return max(runs, default=None, key=lambda p: ((STAMP.search(p.name) or [''])[0], p.stat().st_mtime_ns))


def phase(root, trail, completed, target_rounds):
    if (root / 'external' / 'summary.json').is_file() or len(completed) > target_rounds:
        return 5, target_rounds, 'tsplib60'
    steps, phases = STEP.findall(trail), STAGE.findall(trail)
    next_round = len(completed)
    step = int(steps[-1]) if steps else next_round
    if phases and int(phases[-1][0]) == next_round:
        return step, next_round, phases[-1][1]
    return step, next_round, 'cold' if not next_round else 'thesis'


def formal_progress(root, scope, active, board, stage):
    source = active['source_id']
    cases = set(board)
    if stage == 'synthesis':
        for item in records(scope / 'session' / 'facts.jsonl', {'identity'}):
            cases.update(item['data']['payload']['state']['counterexample']['cases'])
            break
    matches = {r['data']['case']: r['data']['record']['valid'] for r in records(
        root / 'measurements' / 'facts.jsonl', {'measurement'}, contains=source.encode('ascii'))
        if r['data']['source'] == source and r['data']['case'] in cases}
    return f'正式评测 {len(matches)}/{len(cases)} 道，合法 {sum(matches.values())}'


def stage_status(root, number, stage, profile, board):
    scope = root / 'rounds' / f'{number:02d}' / stage
    research = scope / 'research' / 'facts.jsonl'
    used = sum(1 for _ in records(scope / 'budget' / 'facts.jsonl', {'round_model_request'}))
    session = list(records(scope / 'session' / 'facts.jsonl', {'model_completed', 'tool_started', 'tool_completed'}))
    turns = sum(row['kind'] == 'model_completed' for row in session)
    formal = [e['data'] for e in records(research, {'formal_started'})]
    finished = sum(1 for _ in records(research, {'formal_result'}))
    print(f'模型请求 {used}/{profile["turns"][stage]}，完成响应 {turns}；'
          f'全板尝试 {len(formal)}/2' if stage in ('thesis', 'synthesis') else
          f'模型请求 {used}/{profile["turns"][stage]}，完成响应 {turns}；全板尝试不适用')
    if len(formal) > finished:
        print(formal_progress(root, scope, formal[-1], board, stage))
        return
    done = {row['data']['call_id'] for row in session if row['kind'] == 'tool_completed'}
    for row in reversed(session):
        data = row['data']
        if row['kind'] != 'tool_started' or data['call_id'] in done:
            continue
        call = data['call']['function']
        cases = json.loads(call['arguments']).get('cases', [])
        if call['name'] in ('compare_sources', 'measure_counterexamples', 'measure_frontier') and cases:
            if call['name'] == 'compare_sources':
                received = {x['data']['case'] for x in records(research, {'probe_pair'})
                            if x['time'] >= row['time'] and x['data']['case'] in cases}
                print(f'当前配对探针 {len(received)}/{len(cases)} 道')
            else:
                pool = None
                for entry in records(scope / 'session' / 'facts.jsonl', {'identity'}):
                    payload = entry['data']['payload']
                    pool = {payload['parent']}
                    if call['name'] == 'measure_counterexamples':
                        state = payload['state']
                        pool = {state['draft_source_id'], *state['historical_pool']}
                    break
                if pool:
                    finished = {case: set() for case in cases}
                    for event in records(root / 'measurements' / 'facts.jsonl', {'measurement'}):
                        item = event['data']
                        if item['case'] in finished and item['source'] in pool:
                            finished[item['case']].add(item['source'])
                    print(f'当前测量 {sum(v == pool for v in finished.values())}/{len(cases)} 道')
        break


def show(root):
    if root is None:
        print('尚无 FCE 实验。Step 0 / Round 0 / cold 待启动。')
        return
    manifest = json.loads((root / 'fce_manifest.json').read_bytes())
    profile = manifest['profile']
    rows = list(records(root / 'training' / 'facts.jsonl', {'round', 'archive_bootstrap'}))
    completed = [row['data'] for row in rows if row['kind'] == 'round']
    trail = tail(root / 'progress.log')
    step, number, stage = phase(root, trail, completed, profile['rounds'])
    summary = root / 'external' / 'summary.json'
    if summary.is_file():
        state = '完成' if json.loads(summary.read_bytes())['valid'] else '外测结束，有无效结果'
    else:
        state = '持有运行锁' if (root / 'owner.lock').is_file() else '未运行或已暂停'
    print(root)
    print(f'Step {step} / Round {number} / {stage} | {state} | workers={profile["workers"]}')
    if stage == 'tsplib60':
        external = root / 'external'
        plan = external / 'plan.json'
        if plan.is_file():
            planned = json.loads(plan.read_bytes())
            sources, total = planned['sources'], planned['cases_per_source']
        elif summary.is_file():
            sources, total = json.loads(summary.read_bytes())['results'], 60
        else:
            sources = {sid for row in completed for sid in [row['champion'], *row['candidates']]}
            total = 60
        folders = external / 'by_source'
        count = sum(CASE_FILE.fullmatch(f.name) is not None for sid in sources
                    if (folders / sid).is_dir() for f in (folders / sid).iterdir())
        print(f'外测已落盘 {count}/{total * len(sources)} 题次')
    else:
        board = completed[-1]['board'] if completed else []
        stage_status(root, number, stage, profile, board)
        ledger = root / 'measurements' / 'facts.jsonl'
        if ledger.is_file():
            count = ledger.read_bytes().count(b'"kind": "measurement"')
            print(f'累计训练测量 {count} 题次')
    selections = [row['data'].get('selection') for row in rows if row['data'].get('selection')]
    if selections:
        selection = selections[-1]
        rank = ' > '.join(f'{sid[:8]}({selection["scores"][sid]:+.5f}%)' for sid in selection['ranking'])
        print(f'精英档案 {rank}；下轮亲本 {selection["next_parent"][:8]}')
    else:
        print('精英档案尚无排名')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    show(args.run_dir.resolve() if args.run_dir else latest(PROJECT / 'experiments' / 'cef_fce_trial'))


if __name__ == '__main__':
    main()
