"""Generate and verify the shared zero-shot initial solver."""

from cef.store import durable_write
from .contract import TASK, check_source
from .llm_metering import extract_module
from .persistence import read, save


def bootstrap_verified_zero_seed(root, llm, evaluator):
    path = root / 'initial.py'
    state_path = root / 'bootstrap_state.json'
    pilot = list(evaluator.board.cases)[:2]
    state = read(state_path, dict(attempt=0, candidate='', feedback=''))
    if path.is_file():
        code = path.read_bytes().decode('utf-8')
        check_source(code)
        if any(row['objective'] is None for row in evaluator.evaluate(code, pilot)):
            raise ValueError('saved initial solver failed its two-case gate')
        return code
    for attempt in range(state['attempt'], 6):
        prompt = TASK
        if attempt:
            prompt += f'\nRepair the failed module below.\nError: {state["feedback"]}\n{state["candidate"]}'
        answer = llm.ask(prompt, scope=f'bootstrap/{attempt}', replay=True)
        try:
            source = extract_module(answer)
            check_source(source)
            rows = evaluator.evaluate(source, pilot)
            errors = [row['error'] for row in rows if row['objective'] is None]
            if errors:
                raise ValueError(f'two-case gate failed: {errors}')
        except (ValueError, SyntaxError) as exc:
            state = dict(attempt=attempt + 1, candidate=answer, feedback=str(exc))
            save(state_path, state)
        else:
            durable_write(path, source)
            return source
    raise ValueError('zero-shot bootstrap and five repairs failed: ' + state['feedback'])
