"""M8 — Consensus Variation of belief across the fleet (§7.3)."""

from __future__ import annotations

import numpy as np


def m8_consensus_variation(result) -> float:
    cell_values: dict[tuple[int, int], list[float]] = {}
    for _, bmap in result.belief_maps_final.items():
        for cell, val in bmap.items():
            cell_values.setdefault(cell, []).append(val)
    variances = [np.var(v) for v in cell_values.values() if len(v) >= 2]
    return float(np.mean(variances)) if variances else 0.0
