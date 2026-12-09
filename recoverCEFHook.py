"""Offline recovery for the known built-in research finish contract."""
import argparse
from pathlib import Path
from cef.research_hook_recovery import recover_run


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    result=recover_run(args.run,check=args.check)
    if args.check:print(result)
    else:
        print('Recovered: '+str(result))
        print('Resume: python .\\runCEFAuto.py --resume "'+str(result)+'"')
