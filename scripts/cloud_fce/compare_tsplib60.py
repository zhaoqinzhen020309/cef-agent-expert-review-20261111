"""Compare a TSPLIB60 result against the bundled historical rulers."""

import argparse
from pathlib import Path

from cef.cloud_results import compare_rulers, historical_rulers, print_comparisons, read_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary', type=Path, help='aggregate external/summary.json or a per-source summary.json')
    args = parser.parse_args()
    try:
        table = compare_rulers([read_cases(args.summary)], historical_rulers())
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print_comparisons(table)


if __name__ == '__main__':
    main()
