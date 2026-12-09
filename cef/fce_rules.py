"""Falsification and promotion predicates independent of problem geometry."""
import ast
from itertools import combinations
import math
from statistics import fmean

from .patch import check_source, observer_capable
from .stable_selection import relative_score


def compare(new, old):
    pairs = list(zip(new, old, strict=True))
    if not pairs or any(not math.isfinite(v) or v <= 0 for pair in pairs for v in pair):
        raise ValueError('positive finite paired objectives required')
    direction = [0 if math.isclose(a, b, rel_tol=1e-12) else (1 if a > b else -1)
                 for a, b in pairs]
    log_ratios = [math.log(a / b) if d else 0.0 for (a, b), d in zip(pairs, direction)]
    percentages = [100 * (a / b - 1) if d else 0.0 for (a, b), d in zip(pairs, direction)]
    return dict(delta=log_ratios, mean_delta=fmean(log_ratios), per_case_pct=percentages,
                mean_pct=fmean(percentages), wins=direction.count(-1),
                losses=direction.count(1), ties=direction.count(0))


def antithesis(draft, historical, count, min_losses):
    if not historical or len(draft) != count or any(len(row) != count for row in historical.values()):
        raise ValueError('counterexample batch must have complete paired rows')
    legal = {source: compare(draft, row) for source, row in historical.items()
             if None not in draft and None not in row}
    if not legal:
        return dict(confirmed=False, valid=False, reason='no single historical solver has a complete legal pair')
    source = max(sorted(legal), key=lambda sid: (legal[sid]['mean_pct'], legal[sid]['losses']))
    evidence = legal[source]
    evidence.update(valid=True, reference_source=source, references=[source] * count,
                    reference_objectives=historical[source])
    evidence['confirmed'] = (evidence['losses'] >= min_losses
                             and evidence['mean_pct'] - 0.15 > 1e-12)
    return evidence


def select_elites(lengths, seed, stagnation):
    if not lengths or not seed or any(len(row) != len(seed) for row in lengths.values()) or any(
            x is None or not math.isfinite(x) or x <= 0 for row in [seed, *lengths.values()] for x in row):
        raise ValueError('archive selection requires complete legal board measurements')
    wins = dict.fromkeys(lengths, 0)
    scores = {sid: relative_score(row, seed) for sid, row in lengths.items()}
    matches = []
    for left, right in combinations(lengths, 2):
        pair = compare(lengths[left], lengths[right])
        winners = pair['wins'] - pair['losses']
        if winners:
            wins[left if winners > 0 else right] += 1
        matches.append(dict(left=left, right=right, **{k: pair[k] for k in ('wins', 'losses', 'ties')}))
    ranking = sorted(lengths, key=lambda sid: (-wins[sid], scores[sid], sid))
    counts = {sid: stagnation.get(sid, 0) for sid in lengths}
    parent = min(ranking, key=counts.__getitem__)
    alternatives = [sid for sid in ranking if sid != parent]
    complement = max(alternatives, default=None, key=lambda sid: fmean(
        max(0.0, p - q) / z for p, q, z in zip(lengths[parent], lengths[sid], seed, strict=True)))
    return dict(champion=ranking[0], next_parent=parent, complement=complement, ranking=ranking,
                scores=scores, matchup_wins=wins, matches=matches, stagnation_count=counts)


def promotion(candidate, parent, seed, witnesses, counterexample=None):
    if len(candidate) != len(parent) or not candidate or any(v is None for v in candidate + parent):
        return dict(accepted=False, reason='incomplete legal board', failed_checks=['legal_board'])
    pair = compare(candidate, parent)
    c_score, p_score = relative_score(candidate, seed), relative_score(parent, seed)
    witness_pct = compare([candidate[i] for i in witnesses], [parent[i] for i in witnesses])['mean_pct'] if witnesses else None
    checks = {'board_mean_improved': p_score - c_score > 1e-12,
              'board_wins_at_least_losses': pair['wins'] >= pair['losses'],
              'protected_regression_at_most_0.02_pct': witness_pct is None or witness_pct - 0.02 <= 1e-12}
    report = dict(board=pair, candidate_score_pct=c_score, parent_score_pct=p_score,
                  protected_regression_pct=witness_pct)
    if counterexample is not None:
        if isinstance(counterexample, dict):
            new, old = counterexample['new'], counterexample['old']
            in_board = counterexample['origin'] == 'in_board'
        else:
            new, old = counterexample
            in_board = False
        if any(v is None for v in new):
            checks['legal_counterexample'] = False
            report['reason'] = 'incomplete legal counterexample'
        else:
            repaired = compare(new, old)
            combined = pair if in_board else compare(candidate + new, parent + old)
            checks['counterexample_regression_at_most_0.05_pct'] = repaired['mean_pct'] - 0.05 <= 1e-12
            if not in_board:
                checks['combined_wins_at_least_losses'] = combined['wins'] >= combined['losses']
            report.update(counterexample=repaired, combined=combined)
    failures = [name for name, passed in checks.items() if not passed]
    return dict(report, accepted=not failures, failed_checks=failures)


def early_regret(record, limit):
    if not record['valid']:
        return None
    if record['solver_elapsed'] <= 0.2 * limit:
        return 0.0
    early = next((c['objective'] for c in record.get('progress', {}).get('checkpoints', [])
                  if math.isclose(c['at_s'], 0.2 * limit)), None)
    if early is None:
        return None
    return max(0.0, math.log(early / record['objective']))


def frontier_board(board, protected, external_witnesses, challenges, retention, protection_cap,
                   *, in_board_witnesses=()):
    pool = set(board) | set(external_witnesses) | set(challenges)
    locked = (set(protected) | set(external_witnesses) | set(in_board_witnesses)) & pool
    lock_order = sorted(locked, key=lambda cid: (-retention[cid][0], cid))
    locked = set(lock_order[:min(protection_cap, len(board))])
    order = sorted(pool - locked, key=lambda cid: (-retention[cid][0], -retention[cid][1], cid))
    return lock_order[:len(locked)] + order[:len(board) - len(locked)], locked


TERMINAL = (ast.Return, ast.Raise, ast.Break, ast.Continue)


def _terminal(statement):
    return isinstance(statement, TERMINAL) or (isinstance(statement, ast.If)
           and bool(statement.body) and bool(statement.orelse)
           and _terminal(statement.body[-1]) and _terminal(statement.orelse[-1]))


def _guard_interval(statement):
    if not isinstance(statement, ast.If) or not isinstance(statement.test, ast.Compare):
        return None
    test = statement.test
    if (not isinstance(test.left, ast.Name) or len(test.ops) != 1
            or not isinstance(test.comparators[0], ast.Constant)
            or type(test.comparators[0].value) not in (int, float)):
        return None
    x = test.comparators[0].value
    op = type(test.ops[0])
    # Bounds ordered as (number, side): -1 is just below x, +1 just above it.
    limits = {ast.Lt: ((-math.inf, 0), (x, -1)), ast.LtE: ((-math.inf, 0), (x, 0)),
              ast.Gt: ((x, 1), (math.inf, 0)), ast.GtE: ((x, 0), (math.inf, 0)),
              ast.Eq: ((x, 0), (x, 0))}
    return (test.left.id, *limits[op]) if op in limits else None


def _check_statement_list(statements):
    for previous, current in zip(statements, statements[1:]):
        if _terminal(previous):
            raise ValueError(f'unreachable statements after line {previous.lineno}')
        prior, later = _guard_interval(previous), _guard_interval(current)
        if (prior and later and prior[0] == later[0] and previous.body
                and _terminal(previous.body[-1]) and not previous.orelse
                and prior[1] <= later[1] and later[2] <= prior[2]):
            raise ValueError(f'unreachable guarded branch at line {current.lineno}')


def _bare_reraises(statements, continuation=False):
    for statement in reversed(statements):
        if isinstance(statement, ast.Raise):
            continuation = statement.exc is None
        elif isinstance(statement, ast.If):
            continuation = (_bare_reraises(statement.body, continuation)
                            and _bare_reraises(statement.orelse, continuation))
        elif not isinstance(statement, (ast.Pass, ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign)):
            continuation = False
    return continuation


def _same_scope(statements):
    for node in statements:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            yield from _same_scope(ast.iter_child_nodes(node))


def _constant_assignment(statement):
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target, value = statement.targets[0], statement.value
    elif isinstance(statement, ast.AnnAssign) and isinstance(statement.annotation, ast.Name):
        target, value = statement.target, statement.value
    else:
        return False
    if not isinstance(target, ast.Name):
        return False
    if isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub)):
        return (isinstance(value.operand, ast.Constant)
                and type(value.operand.value) in (int, float, complex))
    return isinstance(value, ast.Constant) and value.value is not Ellipsis


def _catches_only(handler, allowed):
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    return bool(types) and all(isinstance(node, ast.Name) and node.id in allowed for node in types)


def _check_exception_guards(tree):
    nodes = list(ast.walk(tree))
    local_functions = {n.name for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    local_functions.update(n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                           and n.id == 'observer')
    local_methods = {member.name for n in nodes if isinstance(n, ast.ClassDef)
                     for member in n.body if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef))}
    imports = (ast.Import, ast.ImportFrom)
    loops = (ast.For, ast.AsyncFor, ast.While, ast.comprehension)
    try_nodes = (ast.Try, getattr(ast, 'TryStar', ast.Try))

    def local_call(node):
        return isinstance(node, ast.Call) and (
            isinstance(node.func, ast.Name) and node.func.id in local_functions
            or isinstance(node.func, ast.Attribute) and node.func.attr in local_methods
            or isinstance(node.func, ast.Lambda))

    for node in nodes:
        if not isinstance(node, try_nodes):
            continue
        for exit_node in _same_scope(node.finalbody):
            if isinstance(exit_node, (ast.Return, ast.Break, ast.Continue)):
                raise ValueError(f'line {exit_node.lineno}: {type(exit_node).__name__.lower()} in finally can suppress an exception')

        for handler in node.handlers:
            if _bare_reraises(handler.body):
                continue

            if (node in tree.body and _catches_only(handler, {'ImportError', 'ModuleNotFoundError'})
                    and any(isinstance(stmt, imports) for stmt in node.body)
                    and all(isinstance(stmt, imports) or _constant_assignment(stmt) for stmt in node.body)
                    and all(isinstance(stmt, ast.Pass) or _constant_assignment(stmt) for stmt in handler.body)):
                continue

            guarded = node.body[0].value if len(node.body) == 1 and isinstance(node.body[0], ast.Expr) else None
            if (isinstance(guarded, ast.Call) and isinstance(guarded.func, ast.Name)
                    and guarded.func.id == 'observer' and 'observer' not in local_functions
                    and _catches_only(handler, {'Exception', 'TypeError', 'ValueError', 'KeyError',
                                                'RuntimeError', 'ArithmeticError', 'IndexError'})
                    and len(handler.body) == 1 and isinstance(handler.body[0], ast.Pass)
                    and not any(local_call(child) for child in ast.walk(guarded))):
                continue

            if (_catches_only(handler, {'TypeError', 'ValueError', 'KeyError'})
                    and len(handler.body) == 1 and _constant_assignment(handler.body[0])
                    and not any(isinstance(child, loops) or local_call(child)
                                for stmt in node.body for child in ast.walk(stmt))):
                continue

            raise ValueError(f'line {handler.lineno}: except must re-raise with bare raise or use a limited fallback '
                             f'(try at line {node.lineno})')


def clean_solver(source, *, require_observer=True):
    """Reject statically provable dead branches and unreached top-level helpers."""
    tree = check_source(source)
    _check_exception_guards(tree)
    if require_observer and not observer_capable(tree):
        raise ValueError('solve must accept keyword-only observer=None and report incumbent tours')
    functions = {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}

    def names(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}

    roots = {'solve'}
    for node in tree.body:
        if node not in functions.values():
            roots |= names(node) & functions.keys()
    live = set()
    while roots - live:
        name = min(roots - live)
        live.add(name)
        roots |= names(functions[name]) & functions.keys()
    if functions.keys() - live:
        raise ValueError('unused top-level functions: ' + ', '.join(sorted(functions.keys() - live)))

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            try:
                truth = bool(ast.literal_eval(node.test))
            except (ValueError, TypeError, SyntaxError):
                pass
            else:
                impossible = node.body if not truth else (node.orelse if isinstance(node, (ast.If, ast.IfExp)) else [])
                if impossible:
                    raise ValueError(f'unreachable constant branch at line {node.lineno}')
        for _, body in ast.iter_fields(node):
            if isinstance(body, list) and body and all(isinstance(item, ast.stmt) for item in body):
                _check_statement_list(body)
    return tree

