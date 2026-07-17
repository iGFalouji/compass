"""M18 — Intra-fleet Path Divergence (IPD, §7-extra).

Mean pairwise Fréchet distance between all agent trajectories within a
single episode:

    IPD = (2 / N(N-1)) * Σ_{i<j} d_F(π_i, π_j)

where d_F is the discrete Fréchet distance (analysis/similarity/core.py).

Interpretation:
  - High IPD  → agents used spatially diverse, separated routes.
  - Low  IPD  → agents converged on similar corridors.

In noise-free SELF mode agents plan independently on separate belief maps
and typically diverge spatially.  Fusion modes can increase or decrease
IPD depending on whether shared beliefs lead to route de-confliction or
herding.  IPD therefore adds a complementary signal to M1 NSR and M2 PE.

Only agents whose path has ≥ 2 steps are included; returns nan when the
fleet has fewer than 2 eligible agents.
"""

from __future__ import annotations

import numpy as np

from analysis.similarity.core import frechet


def m18_ipd(result) -> float:
    """Mean pairwise discrete Fréchet distance across agent trajectories."""
    eligible = [
        aid for aid, path in result.paths.items() if len(path) >= 2
    ]
    if len(eligible) < 2:
        return float("nan")
    arrays = {
        aid: np.array(result.paths[aid], dtype=np.float64)
        for aid in eligible
    }
    dists: list[float] = []
    for i, a in enumerate(eligible):
        for b in eligible[i + 1 :]:
            d, _ = frechet(arrays[a], arrays[b])
            dists.append(d)
    return float(np.mean(dists)) if dists else float("nan")
