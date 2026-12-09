"""Frozen supplemental panel quotas and geometry checks for TSP v1.2."""
from collections import Counter
from itertools import accumulate

import numpy as np

from .recipes import dispatch

QUOTAS = {100: 14, 500: 7, 1000: 11}
SHORT_FRACTION = .2


def dynamic_plan(rules, seeds):
    """The host fixes the size and case ID before the rule dispatch."""
    if len(seeds) != sum(QUOTAS.values()) or {r.get("n_cities") for r in rules} != QUOTAS.keys():
        raise ValueError("Provide generator rules for all three sizes: 100, 500 and 1000.")
    boundaries = [0, *accumulate(QUOTAS.values())]
    plan = []
    for (size, first, last) in zip(QUOTAS, boundaries, boundaries[1:]):
        group = [r for r in rules if r["n_cities"] == size]
        for index, item in enumerate(dispatch(group, seeds[first:last]), first):
            plan.append(dict(item, id=f"dynamic_{index:04d}", index=index, panel_role="dynamic32"))
    return plan


def topology(points, matrix):
    """Identify balanced separated clusters, strips, rings and diffuse clouds."""
    n = len(points)
    distances = np.array(matrix, dtype=float, copy=True)
    np.fill_diagonal(distances, np.inf)
    adjacency = distances <= 4 * np.median(distances.min(axis=1))
    unseen = np.ones(n, dtype=bool)
    component_sizes = []
    for i in range(n):
        if not unseen[i]:
            continue
        unseen[i] = False
        frontier = [i]
        count = 1
        while frontier:
            near = np.flatnonzero(adjacency[frontier.pop()] & unseen)
            unseen[near] = False
            count += len(near)
            frontier.extend(near.tolist())
        component_sizes.append(count)
    share = max(component_sizes) / n
    radii = np.linalg.norm(points - points.mean(axis=0), axis=1)
    eigenvalues = np.linalg.eigvalsh(np.cov(points.T))
    aspect = float(np.sqrt(eigenvalues[-1] / max(eigenvalues[0], 1e-15)))
    if sum(c >= max(3, .01*n) for c in component_sizes) >= 3 and share <= .80:
        family = "multicluster"
    elif aspect >= 2:
        family = "strip"
    elif np.quantile(radii, .10) >= .72*np.median(radii):
        family = "ring"
    else:
        family = "diffuse"
    return dict(family=family, largest_component_share=share, components=len(component_sizes), aspect=aspect)


def validate_panel(rows, anchors=None, *, validate_topology=True):
    """Validate actual rows, not declared generator weights or family names."""
    if len(rows) != 64 or len({r["id"] for r in rows})!=64:
        raise ValueError("The supplemental panel must contain 64 distinct cases.")
    for part, name in ((rows[:32],"anchor32"),(rows[32:],"dynamic32")):
        if (any(r.get("panel_role") != name for r in part)
                or Counter(r["n_cities"] for r in part) != QUOTAS):
            raise ValueError(f"{name} must contain 14/7/11 cases at 100/500/1000 cities.")
    if anchors is not None:
        def identity(row):
            return {key: value for key, value in row.items() if key != "training_baseline"}
        if [identity(r) for r in rows[:32]] != [identity(r) for r in anchors]:
            raise ValueError("Frozen anchor32 changed.")
    if validate_topology:
        validate_dynamic_topology(rows[32:])


def validate_dynamic_topology(rows):
    for size in QUOTAS:
        group = [r for r in rows if r["n_cities"] == size]
        families = Counter(r["geometry"]["family"] for r in group)
        if sum(count >= 2 for count in families.values()) < 2:
            raise ValueError(f"Dynamic {size}-city cases need at least two observed geometry families, "
                             f"with at least two cases per family. Observed: {dict(families)}")
