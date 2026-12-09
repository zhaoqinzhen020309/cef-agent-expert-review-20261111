"""Run the external baselines on the frozen TSP board."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from cef.store import durable_write, process_lock
from . import run_gepa, run_shinka, run_textgrad
from .bootstrap import bootstrap_verified_zero_seed
from .evaluator import Evaluator, frozen_board, tsplib60
from .llm_metering import LlmLedger, MODEL, python_fence
from .persistence import read, save

METHODS = dict(textgrad=run_textgrad, gepa=run_gepa, shinka=run_shinka)
# Only emitted by the offline fixture. Formal bootstrap receives the task text alone.
DRY_SOLVER = """\
import numpy as np

def solve(instance, time_limit_s, seed, observer=None):
    tour = np.arange(len(instance['distance_matrix']), dtype=np.int64)
    if observer is not None:
        observer(tour)
    return tour
"""


class OfflineClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)

    def close(self):
        pass

    def create(self, *, messages, **options):
        from contextlib import nullcontext

        body = messages[-1]['content']
        system = messages[0]['content'] if messages[0]['role'] == 'system' else ''
        changed = DRY_SOLVER.replace('return tour', 'return tour[::-1]')
        if '<IMPROVED_VARIABLE>' in system:
            text = '<IMPROVED_VARIABLE>' + changed + '</IMPROVED_VARIABLE>'
        elif '<SEARCH>' in system or '<<<<<<< SEARCH' in system:
            text = '<NAME>ReverseTour</NAME>\n<DESCRIPTION>Reverse traversal.</DESCRIPTION>\n'
            text += '<<<<<<< SEARCH\n    return tour\n=======\n    return tour[::-1]\n>>>>>>> REPLACE'
        elif '<CODE>' in system:
            text = '<NAME>ReverseTour</NAME>\n<DESCRIPTION>Reverse traversal.</DESCRIPTION>\n'
            text += '<CODE>\n' + python_fence(changed) + '\n</CODE>'
        elif body.startswith('Write a complete Python module') and len(messages) == 1:
            text = python_fence(DRY_SOLVER)
        elif 'OUTPUT_OF_FUNCTION' in body:
            text = 'Consider the orientation of the returned tour.'
        else:
            text = python_fence(changed)
        usage = SimpleNamespace(model_dump=lambda: dict(prompt_tokens=10, completion_tokens=20,
                                  total_tokens=30, prompt_cache_hit_tokens=4,
                                  completion_tokens_details=dict(reasoning_tokens=8)))
        delta = SimpleNamespace(content=text, reasoning_content='Offline verification')
        choice = SimpleNamespace(delta=delta, finish_reason='stop')
        return nullcontext(iter([SimpleNamespace(id='offline', choices=[choice], usage=usage)]))


def _evaluate(root, args, board, llm, methods):
    params = dict(seed=args.seed, workers=args.workers, dev_limit=60.0, ext_limit=60.0)
    identity = dict(version=1, board_origin=board.origin, dev_cases=list(board.cases),
                    model=MODEL, offline=args.dry_run, **params)
    binding = root / 'protocol.json'
    previous = read(binding)
    if previous is not None and previous != identity:
        raise ValueError('run directory is bound to a different baseline protocol')
    if previous is None:
        save(binding, identity)
    with Evaluator(root / 'ledger', board, **params) as evaluator:
        initial = bootstrap_verified_zero_seed(root, llm, evaluator)
        pilot = list(evaluator.records.values())
    external_data = tsplib60() if args.eval_external else None
    result = {}
    for method in methods:
        folder = root / method
        state = folder / 'search_done.json'
        summary_path = folder / 'summary.json'
        saved = read(summary_path)
        if saved is not None and (not args.eval_external or 'external' in saved):
            result[method] = saved
            continue
        with Evaluator(folder / 'ledger', board, **params) as evaluator:
            evaluator.seed_receipts(initial, pilot)
            evaluator.external_cases = external_data
            native = read(state)
            if native is None:
                print(f'{method}: starting or resuming native search', flush=True)
                if args.dry_run and method == 'textgrad':
                    # Shorten evaluations without replacing TextGrad's optimizer.
                    original = evaluator.evaluate

                    def smoke(source, cases=None):
                        return original(source, list(board.cases)[:2] if cases is None else cases)
                    evaluator.evaluate = smoke
                    native = METHODS[method].run(folder, initial, llm, evaluator, iterations=1)
                elif args.dry_run and method == 'gepa':
                    native = METHODS[method].run(folder, initial, llm, evaluator,
                                                 max_calls=9, cases=list(board.cases)[:2])
                elif args.dry_run:
                    native = METHODS[method].run(folder, initial, llm, evaluator,
                                                 generations=2, dry_run_cases=2)
                else:
                    native = METHODS[method].run(folder, initial, llm, evaluator)
                save(state, native)
            champion, count = evaluator.champion()
            outcome = dict(method=method, status='complete', board_origin=board.origin,
                           full_candidate_evals=count, native=native, champion=champion)
            if args.dry_run:
                outcome['status'] = 'validated_only'
                if args.eval_external:
                    outcome['external'] = dict(status='validated_only', suite='TSPLIB60', count=len(external_data))
            else:
                if champion is None:
                    raise RuntimeError(f'{method}: no legal development champion')
                source = evaluator.source(champion['source_id'])
                durable_write(folder / 'solver.py', source)
                if args.eval_external:
                    outcome['external'] = evaluator.external(source)
            save(summary_path, outcome)
            result[method] = outcome
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=[*METHODS, 'all'], default='all')
    parser.add_argument('--run-dir', type=Path, default=Path('experiments/ext_baselines_s2025'))
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('--eval-external', action='store_true')
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument('--dry-run', action='store_true')
    flags.add_argument('--ping-api', action='store_true')
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error('--workers must be positive')

    if args.ping_api:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        with process_lock(args.run_dir / '.baselines.lock'), closing(LlmLedger(args.run_dir / 'ledger')) as llm:
            reply = llm.complete([dict(role='user', content='Reply with only API PING OK.')], scope='ping')
        if not reply.text.strip() or reply.finish_reason != 'stop' or not reply.reasoning.strip():
            raise RuntimeError('DeepSeek did not return a complete thinking stream')
        print('API PING OK')
        return

    board = frozen_board(args.seed)
    methods = METHODS if args.method == 'all' else [args.method]
    if args.dry_run:
        with TemporaryDirectory(prefix='cef-ext-dry-') as staging:
            root = Path(staging)
            with closing(LlmLedger(root / 'ledger', client=OfflineClient())) as llm:
                result = _evaluate(root, args, board, llm, methods)
                call_count = len(llm.log.read())
                resumed = _evaluate(root, args, board, llm, methods)
                if resumed != result or len(llm.log.read()) != call_count:
                    raise RuntimeError('completed dry run did not resume without new model calls')
    else:
        root = args.run_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        with process_lock(root / '.baselines.lock'), closing(LlmLedger(root / 'ledger')) as llm:
            result = _evaluate(root, args, board, llm, methods)
    print(json.dumps(dict(board_origin=board.origin, dev_cases=len(board.cases), methods=result), ensure_ascii=False))


if __name__ == '__main__':
    main()
