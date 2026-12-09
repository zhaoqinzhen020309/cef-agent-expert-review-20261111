"""ShinkaEvolve's native mutation, islands, and meta-scratchpad."""

from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from cef.store import durable_write
from .contract import TASK
from .llm_metering import MeteredLoopbackProxy
from .runtime_env import vendor
from .shinka_evaluate import END, START

GENERATIONS = 50


def run(root, initial, llm, evaluator, *, generations=GENERATIONS, dry_run_cases=0):
    vendor('shinka')
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner, sampler
    from shinka.core.summarizer import MetaSummarizer
    from shinka.database import DatabaseConfig, ProgramDatabase
    from shinka.launch import LocalJobConfig

    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    program = root / 'initial.py'
    source = START + initial.rstrip() + '\n' + END + '\n'
    if program.is_file() and program.read_bytes().decode('utf-8') != source:
        raise ValueError('Shinka initial program differs from bootstrap checkpoint')
    if not program.is_file():
        durable_write(program, source)
    random.seed(evaluator.seed)
    np.random.seed(evaluator.seed)
    original_meta_save = MetaSummarizer.save_meta_state
    original_db_init = ProgramDatabase.__init__

    def save_meta(summarizer, filepath):
        target = Path(filepath)
        with TemporaryDirectory(dir=target.parent, prefix='.meta-') as staging:
            staged = Path(staging) / target.name
            original_meta_save(summarizer, str(staged))
            durable_write(target, staged.read_bytes())

    def init_db(database, *args, **kwargs):
        original_db_init(database, *args, **kwargs)
        database.cursor.execute('PRAGMA synchronous = FULL')

    with MeteredLoopbackProxy(llm) as gateway, \
            patch.object(sampler, 'FULL_SYS_FORMATS',
                         [fmt.replace('{language}', 'python') for fmt in sampler.FULL_SYS_FORMATS]), \
            patch.object(sampler, 'CROSS_SYS_FORMAT', sampler.CROSS_SYS_FORMAT.replace('{language}', 'python')), \
            patch.object(MetaSummarizer, 'save_meta_state', save_meta), \
            patch.object(ProgramDatabase, '__init__', init_db):
        evo = EvolutionConfig(
            task_sys_msg=TASK, num_generations=generations, patch_types=['diff', 'full', 'cross'],
            patch_type_probs=[0.6, 0.3, 0.1], meta_rec_interval=10, embedding_model=None,
            use_text_feedback=True, llm_models=[gateway.model], meta_llm_models=[gateway.model],
            llm_dynamic_selection=None, init_program_path=str(program), results_dir=str(root))
        db = DatabaseConfig(num_islands=2, archive_size=40, migration_interval=10, migration_rate=0.1,
                            parent_selection_strategy='weighted', parent_selection_lambda=10.0)
        job = LocalJobConfig(eval_program_path=str(Path(__file__).with_name('shinka_evaluate.py').resolve()),
                             python_executable=sys.executable, numeric_threads_per_job=1,
                             extra_cmd_args=dict(ledger=str(evaluator.ledger.resolve()), seed=evaluator.seed,
                                 workers=evaluator.workers, dev_limit=evaluator.limits['dev'],
                                 dry_run_cases=dry_run_cases))
        runner = ShinkaEvolveRunner(evo, job, db, max_evaluation_jobs=1, max_proposal_jobs=1,
                                   verbose=False, banner_style='minimal')
        runner.run()
        if runner.completed_generations != generations:
            raise RuntimeError(f'Shinka stopped at {runner.completed_generations}/{generations} generations')
    return dict(num_generations=generations, database='programs.sqlite')
