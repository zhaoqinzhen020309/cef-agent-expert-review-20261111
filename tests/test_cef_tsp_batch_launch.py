"""Regression checks for the promoted batch-search experiment entrypoint."""
import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cef.config import file_hash
from cef.patch import check_source, observer_capable
from scripts.cef_alternating_launcher import build_auto_config


def test_entry_rebuilds_reference_for_exact_new_start(tmp_path):
    import runCEFTSPBatch as entry
    settings = entry.settings()
    config, external = build_auto_config(settings, tmp_path / "new", 2025)
    assert config["warm_start_receipt"]["sha256"] == file_hash(settings["initial_solver"])
    assert config["relative_baseline_source"] == config["warm_start_receipt"]
    assert config["fixed_training_panel"] and config["manual_rounds"]
    assert config["evaluation_policy"] == "joint_only"
    assert config["solver_time_limit_s"] == 60 and config["evaluation_workers"] == 8
    assert not config.get("baseline_benchmark")
    assert len(external["instances"]) == 60
    train = config["data_manifest"]["train"]
    assert len(train) == 128 and not any("training_baseline" in row for row in train)
    assert not ({row["id"] for row in train} & {row["id"] for row in external["instances"]})
    focus = config["algorithm_focus"]
    assert "compare_sources" in focus["experiment"]
    assert "host_measurement" not in focus
    assert {row["id"] for row in train if row.get("n_cities") == 1000} >= set(focus["large_training_cases"])
    assert observer_capable(check_source(Path(settings["initial_solver"]).read_text(encoding="utf-8"),
                                         require_research=True))


def test_batch_reports_only_new_best_and_does_not_expose_mutable_incumbent():
    import runCEFTSPBatch as entry
    source = entry.START.read_text(encoding="utf-8")
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_batch_ils"]
    tick = iter([0., 10.])
    matrix = np.zeros((4, 4))
    namespace = dict(np=np, random=__import__("random"), _DIST_NP=matrix,
                     time=SimpleNamespace(monotonic=lambda: next(tick)),
                     _nearest_lists_np=lambda k: [[1]] * 4,
                     _tree_candidates=lambda *args: [[1]] * 4,
                     _fast_neighbors=lambda *args: (0, 2, 0, False),
                     _move_relink=lambda *args: [0, 2, 1, 3],
                     _tour_length=lambda route, d: 3 if route[1] == 2 else 4)
    exec(compile(tree, str(entry.START), "exec"), namespace)
    observed = []
    def report(route):
        observed.append(list(route))
        route[0] = 999  # An observer cannot alter the live solution.
    result = namespace["_batch_ils"]([0, 1, 2, 3], {"distance_matrix": matrix}, 5, 2025, report)
    assert result == [0, 2, 1, 3]
    assert observed == [[0, 2, 1, 3]]

def test_fixed_panel_allows_worker_delivery_without_extending_solve_limit(tmp_path):
    from cef.alternating import AlternatingEngine
    from runCEFTSPBatch import settings

    config, _ = build_auto_config(settings(), tmp_path / "fixed", 2025)
    engine = AlternatingEngine(config, None)
    assert engine.runner.limit == 60
    assert engine.runner.completion_wait_s == 5
