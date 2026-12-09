"""Explicit offline recovery; no API requests and no solver executions."""
import argparse
from pathlib import Path
from cef.submission_recovery import recover_run


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = recover_run(args.run, args.output, check=args.check)
    if args.check:
        import json
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print('Recovered: '+str(result))
        print('Resume: python .\\runCEFAuto.py --resume "'+str(result)+'"')
