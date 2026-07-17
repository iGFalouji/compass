"""M11 — C-Rep: trust-reputation consistency (§7.5).

For each agent i, compare the local trust map TM_i to the reputation
map RP_j of each neighbour j ∈ N_i(t) (best-available snapshot: the
final state in EpisodeResult).  Returns the mean Euclidean distance
between TM_i and RP_j over all co-observed agents.
"""

from __future__ import annotations

import numpy as np


def m11_crep(result) -> float:
    tms = result.trust_maps_final
    rps = getattr(result, "reputation_maps_final", None)
    if not rps:
        return float("nan")
    distances: list[float] = []
    for aid, tm in tms.items():
        for jid, rp_j in rps.items():
            if jid == aid or not rp_j:
                continue
            shared = sorted(set(tm.keys()) & set(rp_j.keys()))
            if not shared:
                continue
            a = np.array([tm[k] for k in shared])
            b = np.array([rp_j[k] for k in shared])
            distances.append(float(np.linalg.norm(a - b) / np.sqrt(len(shared))))
    return float(np.mean(distances)) if distances else float("nan")
