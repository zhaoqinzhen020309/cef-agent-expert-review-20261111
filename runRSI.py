"""Run paired executable-research evolution, independently of final TSPLIB testing."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


def main(argv=None):
    from cef.cli import claim_owner,load_env
    from cef.research_policy import ProgramStore
    from cef.rsi import make_task,make_data_task,evolve,task_identity
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',required=True,help='JSON list: config, parent_source, development, iterations, solver_seed')
    parser.add_argument('--output',required=True,help='New RSI folder, or the same folder to resume')
    parser.add_argument('--updates',type=int,default=1,help='Number of research-program updates; not model response limit')
    parser.add_argument('--scope',choices=('algorithm','data'),default='algorithm')
    parser.add_argument('--registry')
    parser.add_argument('--env-file')
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args(argv)
    path=Path(args.tasks).resolve()
    def resolve(value):
        p=Path(value)
        return p if p.is_absolute() else path.parent/p
    tasks=[]
    rows=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(rows,list) or not rows:raise ValueError('tasks must be a nonempty list')
    for row in rows:
        config=json.loads(resolve(row['config']).read_text(encoding='utf-8-sig'))
        development=json.loads(resolve(row['development']).read_text(encoding='utf-8-sig'))
        parent=resolve(row['parent_source']).read_text(encoding='utf-8-sig')
        if args.scope=='data':
            witness=resolve(row['comparison_source']).read_text(encoding='utf-8-sig')
            tasks.append(make_data_task(config,parent,witness,development,row.get('iterations',1),row.get('solver_seed',2025)))
        else:tasks.append(make_task(config,parent,development,row.get('iterations',1),row.get('solver_seed',2025)))
    if args.updates<1:raise ValueError('updates must be positive')
    if args.check:
        print(f'RSI configuration OK | tasks={len(tasks)} | updates={args.updates} | selection=Pareto | final_test=excluded')
        for task in tasks:print('Task: '+task_identity(task))
        return 0
    load_env(args.env_file)
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=claim_owner(out)
    try:
        registry=Path(args.registry).resolve() if args.registry else ROOT/('data_research_strategies' if args.scope=='data' else 'research_strategies')
        result=evolve(ProgramStore(registry,kind=args.scope),tasks,out,args.updates)
        (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8',newline='\n')
    finally:
        lock.unlink(missing_ok=True)
    print('Selected research program: '+result['selected_program'])
    return 0


if __name__=='__main__':
    raise SystemExit(main())
