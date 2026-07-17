"""M14 — Connected Components proxy over time (§7.4)."""

from __future__ import annotations


def m14_connected_components(result) -> list[int]:
    max_t = max(len(p) for p in result.paths.values())
    cc: list[int] = []
    for t in range(max_t):
        active = sum(
            1 for aid in result.paths
            if t < result.termination_steps.get(aid, max_t)
        )
        cc.append(max(1, active))
    return cc
