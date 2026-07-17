"""M6 — Belief-Map Coverage (Jaccard vs. ground truth, §7.3)."""

from __future__ import annotations

import numpy as np

from env.grid import CELL_OBSTACLE


def m6_belief_map_coverage(result) -> dict[int, float]:
    gt = result.grid_obstacle_mask
    total_obs = int(np.sum(gt == CELL_OBSTACLE))
    out: dict[int, float] = {}
    for aid, bmap in result.belief_maps_final.items():
        explored_obs = sum(1 for _, v in bmap.items() if v > 0.5)
        correct_obs = sum(
            1 for c, v in bmap.items()
            if v > 0.5 and gt[c[0], c[1]] == CELL_OBSTACLE
        )
        union = explored_obs + total_obs - correct_obs
        out[aid] = correct_obs / union if union > 0 else 0.0
    return out
