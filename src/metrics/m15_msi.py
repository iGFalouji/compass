"""M15 — Map Sharing Index (§7.4)."""

from __future__ import annotations

import numpy as np


def m15_map_sharing_index(result) -> float:
    maps = result.belief_maps_final
    aids = list(maps.keys())
    if len(aids) < 2:
        return 0.0
    overlaps: list[float] = []
    for i, a in enumerate(aids):
        for b in aids[i + 1:]:
            shared = set(maps[a].keys()) & set(maps[b].keys())
            union = set(maps[a].keys()) | set(maps[b].keys())
            overlaps.append(len(shared) / len(union) if union else 0.0)
    return float(np.mean(overlaps))
