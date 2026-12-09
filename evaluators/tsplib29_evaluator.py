"""Compatibility names for historical TSPLIB29 analysis scripts.

Formal validation uses :mod:`canonical_tsplib_evaluator`; this module deliberately
contains no second evaluation implementation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from agent_ahd.evaluators.tsplib_protocol import (
    CANONICAL_OPTIMAL_COSTS,
    TSPLIB29_INSTANCES,
    load_tsplib_instance,
)


OPTIMAL_COSTS = CANONICAL_OPTIMAL_COSTS


def load_distance_matrix(
    instance_path: str | Path,
    _legacy_reader_path: str | Path | None = None,
) -> np.ndarray:
    return load_tsplib_instance(instance_path)[0]
