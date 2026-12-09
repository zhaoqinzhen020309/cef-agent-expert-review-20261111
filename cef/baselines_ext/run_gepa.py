"""GEPA's native instance frontier over measured full-source programs."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from cef.store import durable_write
from .contract import TASK
from .feedback import case_feedback
from .llm_metering import extract_module, python_fence
from .runtime_env import vendor

MAX_CALLS = 2048
MINIBATCH = 8


def run(root, initial, llm, evaluator, *, max_calls=MAX_CALLS, cases=None):
    gepa = vendor('gepa')
    from gepa.core.state import GEPAState
    from gepa.optimize_anything import MergeConfig

    class Adapter(gepa.GEPAAdapter):
        def evaluate(self, batch, candidate, capture_traces=False):
            measured = evaluator.evaluate(candidate['solver'], dict.fromkeys(batch))
            by_case = {row['case_id']: row for row in measured}
            rows = [by_case[cid] for cid in batch]
            feedback = list(case_feedback(evaluator, rows))
            return gepa.EvaluationBatch(outputs=feedback, scores=[row['stationary_score'] for row in rows],
                                        trajectories=feedback if capture_traces else None)

        def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
            return {name: eval_batch.trajectories for name in components_to_update}

    def reflect(prompt):
        response = llm.ask(prompt, system=TASK, scope='gepa/reflection')
        try:
            return python_fence(extract_module(response))
        except ValueError:
            # Let GEPA evaluate an invalid proposal as score zero with case feedback.
            return python_fence('# Invalid reflection reply: expected one complete solve module.')

    original_save = GEPAState.save

    def durable_save(state, run_dir, *, use_cloudpickle=False):
        with TemporaryDirectory(dir=run_dir, prefix='.checkpoint-') as staging:
            original_save(state, staging, use_cloudpickle=use_cloudpickle)
            for file in Path(staging).iterdir():
                durable_write(Path(run_dir) / file.name, file.read_bytes())

    root.mkdir(parents=True, exist_ok=True)
    board = list(evaluator.board.cases if cases is None else cases)
    merge = MergeConfig(max_merge_invocations=5)
    with patch.object(GEPAState, 'save', durable_save):
        result = gepa.optimize(
            seed_candidate={'solver': initial}, trainset=board, valset=board, adapter=Adapter(),
            reflection_lm=reflect, reflection_minibatch_size=MINIBATCH, skip_perfect_score=False,
            frontier_type='instance', candidate_selection_strategy='pareto', use_merge=True,
            max_merge_invocations=merge.max_merge_invocations, merge_val_overlap_floor=merge.merge_val_overlap_floor,
            max_metric_calls=max_calls, run_dir=str(root), seed=evaluator.seed)
    return dict(max_metric_calls=max_calls, reflection_minibatch_size=MINIBATCH,
                native_candidates=len(result.candidates))
