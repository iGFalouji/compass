"""M5 — Belief-Map Accuracy (F1 vs. ground-truth obstacles, §7.3)."""

from __future__ import annotations

import numpy as np

from env.grid import CELL_OBSTACLE


def m5_belief_map_accuracy(result) -> dict[int, float]:
    gt = result.grid_obstacle_mask
    out: dict[int, float] = {}
    # Pre-compute the full set of GT obstacle cells once per episode.
    all_gt_obs: set[tuple[int, int]] = set(zip(*np.where(gt == CELL_OBSTACLE)))
    for aid, bmap in result.belief_maps_final.items():
        tp = fp = fn = 0
        for cell, val in bmap.items():
            r, c = cell
            predicted = val > 0.5
            actual = gt[r, c] == CELL_OBSTACLE
            if predicted and actual:
                tp += 1
            elif predicted and not actual:
                fp += 1
            elif not predicted and actual:
                fn += 1
        # GT obstacle cells absent from bmap were never seen → always fn.
        fn += len(all_gt_obs - set(bmap.keys()))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        out[aid] = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0
        )
    return out
