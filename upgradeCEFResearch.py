"""Create a completed-boundary research-tool branch; never calls a model."""
import argparse
from cef.workflow_upgrade import upgrade_run


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('--output')
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    result=upgrade_run(args.run,args.output,check=args.check)
    if args.check:print('Upgrade ready | completed rounds='+str(result['completed_rounds'])+' | next round='+str(result['next_round']))
    else:
        print('Upgraded branch: '+str(result))
        print('Next: python .\\runCEFAuto.py --next "'+str(result)+'"')
