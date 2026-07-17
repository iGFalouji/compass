"""M4 variant — CCR based on final free-space beliefs.

This module is intentionally standalone and is NOT wired into the main
aggregator.  It supports exploration/prototyping for the paper analysis.

Definition:
    K_i^free = { c | B_i(c) <= 0.5 }
    CCR_final = | (⋃_i K_i^free) ∩ G_free | / |G_free|
"""

from __future__ import annotations

import numpy as np

from env.grid import CELL_OBSTACLE


def ccr_final_from_beliefs(
    belief_final: np.ndarray,
    gt_grid: np.ndarray,
) -> float:
    """Compute CCR_final from dense final beliefs and GT obstacle mask.

    Parameters
    ----------
    belief_final:
        Array with shape ``(n_agents, H, W)`` containing final belief values.
    gt_grid:
        Ground-truth obstacle mask with shape ``(H, W)``.
    """
    if belief_final.ndim != 3:
        raise ValueError("belief_final must have shape (n_agents, H, W)")
    if gt_grid.ndim != 2:
        raise ValueError("gt_grid must have shape (H, W)")
    if belief_final.shape[1:] != gt_grid.shape:
        raise ValueError("belief_final spatial shape must match gt_grid")

    gt_free = gt_grid != CELL_OBSTACLE
    total_free = int(gt_free.sum())
    if total_free == 0:
        return 0.0

    # Cell is considered free by the fleet if at least one agent predicts <= 0.5.
    union_free_pred = (belief_final <= 0.5).any(axis=0)
    covered_free = int((union_free_pred & gt_free).sum())
    return covered_free / total_free


def ccr_final_proxy_allcells(belief_final: np.ndarray) -> float:
    """Parquet-only proxy when GT free-space is unavailable.

    Uses all grid cells as denominator:
        |⋃_i {c | B_i(c)<=0.5}| / |G|
    """
    if belief_final.ndim != 3:
        raise ValueError("belief_final must have shape (n_agents, H, W)")

    union_free_pred = (belief_final <= 0.5).any(axis=0)
    total_cells = int(np.prod(union_free_pred.shape))
    if total_cells == 0:
        return 0.0
    return float(union_free_pred.sum()) / total_cells

