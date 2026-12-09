import json
from types import SimpleNamespace

import numpy as np
import pytest

from cef import fce_counterexample_witness as witness
from cef.fce_whitebox_sandbox import run_script
from cef.run_staged_validation import staged_inputs, paired_gaps


def test_inverse_mapping_preserves_object_and_objective():
    matrix = np.array([[0, 1, 3, 4], [1, 0, 2, 5], [3, 2, 0, 7], [4, 5, 7, 0]])
    order = np.array([2, 0, 3, 1])
    route = [0, 1, 3, 2]
    remapped = witness.restore_solution(route, order)

    def objective(mat, sol):
        return sum(mat[a, b] for a, b in zip(sol, sol[1:] + sol[:1]))

    assert remapped == [2, 0, 1, 3]
    assert objective(matrix, remapped) == objective(matrix[np.ix_(order, order)], route)


def test_causal_binding_and_identical_shared_inputs():
    from cef.run_ab_single_round import load_ab_fixtures, load_fixtures

    fixtures, sealed = load_fixtures(), load_ab_fixtures()
    clean = staged_inputs('step2b_baseline', 2025, fixtures, sealed, 'fixture')
    treated = staged_inputs('step3_witness', 2025, fixtures, sealed, 'fixture')
    assert clean.__dict__ == treated.__dict__ and clean.reference is None
    assert len(clean.sources) == 2
    assert clean.for_scoring == {c: clean.cached[next(s for s in clean.sources if s != clean.parent), c]['objective']
                                 for c in clean.board}
    codes = witness.lineage_codes(fixtures, clean.parent)
    assert set(codes) == {witness.PARENT_HASH, witness.PREDECESSOR_HASH}
    with pytest.raises(ValueError, match='parent'):
        witness.lineage_codes(fixtures, 'd030da88')
    fake = dict(fixtures, sources=dict(fixtures['sources'], **{
        witness.PREDECESSOR_LABEL: fixtures['sources']['27_R4_7c9b0174']}))
    with pytest.raises(ValueError, match='lineage'):
        witness.lineage_codes(fake, clean.parent)
    reduced = dict(fixtures, sources={k: v for k, v in fixtures['sources'].items() if not k.startswith('27_')})
    assert staged_inputs('step3_witness', 2025, reduced, sealed, 'fixture').__dict__ == clean.__dict__


def test_witness_tool_is_injected_only_in_treatment():
    script = ('x=get_counterexample_witnesses()\n'
              'x[0]["y_better"].append(3)\nprint(get_counterexample_witnesses()[0]["y_better"])')

    def dispatch(op, args, remaining):
        assert op == 'witnesses' and not args and remaining > 0
        return [{'y_better': [1, 0]}]

    with pytest.raises(ValueError, match='get_counterexample_witnesses'):
        run_script(script, 5, dispatch)
    assert run_script(script, 5, dispatch, allow_witnesses=True)['pages'] == ['[1, 0]\n']


def test_select_only_strict_legal_witnesses_and_rank_top_four():
    results = {}
    for i in range(6):
        c = str(i)
        results[c] = dict(parent=dict(valid=True, objective=100.0, solution=[0, 1]),
                          predecessor=dict(valid=True, objective=99.0-i, solution=[1, 0]),
                          relabel_1=dict(valid=False, objective=1.0),
                          relabel_2=dict(valid=True, objective=100.0-1e-10, solution=[0, 1]))
    assert [x['case_id'] for x in witness.select_witnesses(results, dict.fromkeys(results, 500))] == ['5', '4', '3', '2']


def test_compare_reports_only_reported_external_values():
    names = ('<200', '200-499', '500-999', '>=1000')
    report = dict(solver=dict(valid=True, mean_gap_pct=0.3, by_city_count={k: dict(mean_gap_pct=0.3) for k in names}),
                  historical=dict(mean_gap_pct=0.21, by_scale=dict.fromkeys(names, 0.21)))
    clean = dict(solver=dict(valid=True, mean_gap_pct=0.4, by_city_count={k: dict(mean_gap_pct=0.4) for k in names}))
    missing = paired_gaps(report, None)
    valid = paired_gaps(report, clean)
    assert len(missing) == 5 and all(row['delta_clean_pp'] is None for row in missing)
    assert all(row['delta_clean_pp'] == pytest.approx(-0.1) and row['delta_parent_pp'] == pytest.approx(.09)
               for row in valid)


def test_evidence_quartet_commits_atomically_and_resume_reuses_it(tmp_path, monkeypatch):
    from cef.eval_calib_fixtures import load_fixtures

    fixtures = load_fixtures()
    cases = {'c1': dict(n=1000, seed=2026), 'c2': dict(n=200, seed=2025)}
    codes = witness.lineage_codes(fixtures, witness.PARENT_HASH)
    calls = []

    def fake_measure(source, instance, order, adapter, seed):
        calls.append((source, order, seed))
        better = source == codes[witness.PREDECESSOR_HASH]
        return dict(valid=True, solution=[0, 1] if better else [1, 0], objective=100 + int(not better))

    adapter = SimpleNamespace(objective=lambda instance, solution: 100 + solution[0])
    monkeypatch.setattr(witness, 'measure', fake_measure)
    monkeypatch.setattr(witness, 'input_instance', lambda case_id, row: {'id': case_id})
    first = witness.prepare_witnesses(tmp_path, cases, codes, adapter, 4)
    assert len(first) == 1 and first[0]['witness_source_tag'] == 'same_lineage_predecessor'
    assert len(calls) == 4 and sorted(seed for _, _, seed in calls) == [2026] * 4
    assert sum(o is not None for _, o, _ in calls) == 2
    assert witness.prepare_witnesses(tmp_path, cases, codes, adapter, 4) == first
    assert len(calls) == 4
    receipt = tmp_path / 'receipts' / 'c1.json'
    bad = json.loads(receipt.read_text(encoding='utf-8'))
    bad['identity']['sources']['predecessor'] = 'd030da88'
    receipt.write_text(json.dumps(bad), encoding='utf-8')
    with pytest.raises(ValueError, match='identity'):
        witness.prepare_witnesses(tmp_path, cases, codes, adapter, 4)
