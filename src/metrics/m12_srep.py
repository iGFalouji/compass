"""M12 — S-Rep: final reputation map stability across agents (§7.5)."""

from __future__ import annotations

import numpy as np


def m12_srep(result) -> float:
    rps = getattr(result, "reputation_maps_final", None)
    if not rps:
        return float("nan")
    aids = list(rps.keys())
    if len(aids) < 2:
        return 0.0
    diffs: list[float] = []
    for i, a in enumerate(aids):
        for b in aids[i + 1:]:
            shared = sorted(set(rps[a].keys()) & set(rps[b].keys()))
            if not shared:
                continue
            va = np.array([rps[a][k] for k in shared])
            vb = np.array([rps[b][k] for k in shared])
            diffs.append(float(np.linalg.norm(va - vb) / np.sqrt(len(shared))))
    return float(np.mean(diffs)) if diffs else 0.0
