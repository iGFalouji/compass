"""M4 — Collective Coverage Ratio (CCR, §7.2).

Fraction of navigable cells that are covered by the union of all agents'
final belief maps:

    CCR = |⋃_i B_i(T)| / |G_free|

where G_free is the set of non-obstacle cells on the true grid.
Oracle runs return 1.0 by definition (full-state knowledge).
"""

from __future__ import annotations

import numpy as np

from env.grid import CELL_OBSTACLE


def m4_ccr(result) -> float:
    """CCR = |⋃_i B_i(T)| / |G_free|."""
    gt = result.grid_obstacle_mask
    if gt is None:
        return float("nan")
    total_free = int(np.sum(gt != CELL_OBSTACLE))
    if total_free == 0:
        return 0.0
    union: set = set()
    for bmap in result.belief_maps_final.values():
        union.update(bmap.keys())
    # Keep only cells that are actually free on the true grid
    union_free = sum(1 for (r, c) in union if gt[r, c] != CELL_OBSTACLE)
    return union_free / total_free
