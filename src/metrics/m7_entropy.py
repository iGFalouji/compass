"""M7 — Shannon entropy of the final belief map (§7.3)."""

from __future__ import annotations

import numpy as np


def m7_entropy(result) -> dict[int, float]:
    out: dict[int, float] = {}
    for aid, bmap in result.belief_maps_final.items():
        if not bmap:
            out[aid] = 0.0
            continue
        vals = np.clip(np.array(list(bmap.values())), 1e-10, 1 - 1e-10)
        ent = -np.mean(vals * np.log2(vals) + (1 - vals) * np.log2(1 - vals))
        out[aid] = float(ent)
    return out
