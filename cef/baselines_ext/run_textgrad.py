"""TextGrad's source variable, textual gradient and optimizer step."""

from .contract import TASK, check_source
from .feedback import case_feedback, stationary_score
from .llm_metering import MODEL, extract_module
from .persistence import encoded, read, save
from .runtime_env import vendor

ITERATIONS = 10
GRADIENT_MEMORY = 3


def run(root, initial, llm, evaluator, *, iterations=ITERATIONS):
    tg = vendor('textgrad')
    from textgrad.autograd.string_based_ops import StringBasedFunction

    class FullSourceVariable(tg.Variable):
        def get_short_value(self, n_words_offset=10):
            return self.value

    class MeteredEngine(tg.EngineLM):
        model_string = MODEL
        step = 0
        phase = 'backward'
        last = ''

        def generate(self, prompt, system_prompt=None, **kwargs):
            self.last = llm.ask(prompt, system=system_prompt,
                                scope=f'textgrad/{self.step}/{self.phase}', replay=True)
            return self.last

        __call__ = generate

    state_path = root / 'textgrad_state.json'
    state = read(state_path)
    if state is None:
        rows = evaluator.evaluate(initial)
        legal = all(row['objective'] is not None for row in rows)
        state = dict(step=0, code=initial, best_valid_code=initial,
                     best_valid_score=stationary_score(rows) if legal else None, invalid_steps=0,
                     last_error=None, gradients=[])
        save(state_path, state)

    engine = MeteredEngine()
    tg.set_backward_engine(engine, override=True)
    variable = FullSourceVariable(state['code'], requires_grad=True, role_description=TASK)
    optimizer = tg.TextualGradientDescent([variable], engine=engine, gradient_memory=GRADIENT_MEMORY,
                                          constraints=[TASK])
    optimizer.gradient_memory_dict[variable] = state['gradients']

    def evaluate_code(program):
        rows = evaluator.evaluate(program.value)
        payload = dict(cases=list(case_feedback(evaluator, rows)), previous_proposal_error=state['last_error'])
        return encoded(payload)

    loss_fn = StringBasedFunction(evaluate_code, 'Improve total closed-tour length across development cases')
    for step in range(state['step'], iterations):
        optimizer.zero_grad()
        engine.step, engine.phase = step, 'backward'
        loss = loss_fn({'program': variable}, response_role_description='64 case-wise tour receipts')
        loss.backward()
        engine.phase = 'update'
        try:
            optimizer.step()
            proposed = variable.value
        except IndexError:
            optimizer.update_gradient_memory(variable)
            proposed = engine.last

        accepted = False
        try:
            code = extract_module(proposed)
            check_source(code)
            rows = evaluator.evaluate(code)
            invalid = [row['error'] for row in rows if row['objective'] is None]
            if invalid:
                raise ValueError(f'{len(invalid)} invalid cases: {invalid[:3]}')
        except (ValueError, SyntaxError) as exc:
            state['last_error'] = str(exc)
            state['invalid_steps'] += 1
        else:
            score = stationary_score(rows)
            if state['best_valid_score'] is None or score > state['best_valid_score']:
                state.update(best_valid_code=code, best_valid_score=score)
            state.update(code=code, invalid_steps=0, last_error=None)
            accepted = True

        if not accepted and state['invalid_steps'] == 2:
            state.update(code=state['best_valid_code'], invalid_steps=0)
        variable.set_value(state['code'])
        state.update(step=step + 1, gradients=optimizer.gradient_memory_dict[variable][-GRADIENT_MEMORY:])
        optimizer.gradient_memory_dict[variable] = state['gradients']
        save(state_path, state)
    return dict(iterations=state['step'], gradient_memory=GRADIENT_MEMORY)
