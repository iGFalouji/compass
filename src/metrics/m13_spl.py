"""M13 — Success-weighted Path Length (§7.2)."""

from __future__ import annotations

from utils.config import AgentStatus


def m13_spl(result) -> float:
    """SPL = (1/N) Σ_i [S_i · L*_i / max(L_i, L*_i)]."""
    n = result.n_agents
    total = 0.0
    for aid in result.paths:
        s_i = 1.0 if result.statuses[aid] == AgentStatus.SUCCESS.value else 0.0
        l_actual = len(result.paths[aid]) - 1
        sr, sc = result.starts[aid]
        gr, gc = result.goals[aid]
        l_star = max(abs(sr - gr), abs(sc - gc))
        denom = max(l_actual, l_star)
        total += s_i * (l_star / denom if denom > 0 else 1.0)
    return total / n if n > 0 else 0.0
