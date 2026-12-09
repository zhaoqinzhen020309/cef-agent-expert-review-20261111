"""Shinka local evaluation entry point. Candidate files are read as data."""

import argparse
from pathlib import Path
import sys

# Shinka runs this module by filename from its generation directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from cef.baselines_ext.evaluator import Evaluator, frozen_board
from cef.baselines_ext.feedback import case_feedback, stationary_score
from cef.baselines_ext.persistence import encoded, save

START = '# EVOLVE-BLOCK-START\n'
END = '# EVOLVE-BLOCK-END'


def unwrap(source):
    if source.startswith(START) and source.rstrip().endswith(END):
        return source[len(START):source.rindex(END)].rstrip() + '\n'
    return source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--program_path', type=Path, required=True)
    parser.add_argument('--results_dir', type=Path, required=True)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--workers', type=int, required=True)
    parser.add_argument('--dev_limit', type=float, required=True)
    parser.add_argument('--dry_run_cases', type=int, default=0)
    args = parser.parse_args()
    source = unwrap(args.program_path.read_bytes().decode('utf-8'))
    board = frozen_board(args.seed)
    case_ids = list(board.cases)[:args.dry_run_cases] if args.dry_run_cases else None
    with Evaluator(args.ledger, board, seed=args.seed, workers=args.workers,
                   dev_limit=args.dev_limit, ext_limit=60.0) as evaluator:
        rows = evaluator.evaluate(source, case_ids)
        feedback = list(case_feedback(evaluator, rows))
        score = stationary_score(rows)
        correct = all(row['objective'] is not None for row in rows)
    save(args.results_dir / 'correct.json', dict(correct=correct))
    save(args.results_dir / 'metrics.json', dict(combined_score=round(score * 10000.0, 4),
                                                public=dict(stationary_score=score, n_cases=len(rows)),
                                                text_feedback=encoded(feedback)))


if __name__ == '__main__':
    main()
