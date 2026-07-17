"""D1–D5 diagnostic metrics (§7.7)."""

from __future__ import annotations

import numpy as np

from metrics.m1_nsr import m1_nsr
from metrics.m15_msi import m15_map_sharing_index
from utils.config import AgentStatus


def d1_trust_accuracy(result) -> float:
    """Difference in mean trust between successful and crashed agents."""
    succeeded_trust: list[float] = []
    crashed_trust: list[float] = []
    for aid, tm in result.trust_maps_final.items():
        avg_trust = (
            float(np.mean([v for k, v in tm.items() if k != aid]))
            if len(tm) > 1 else 0.5
        )
        if result.statuses[aid] == AgentStatus.SUCCESS.value:
            succeeded_trust.append(avg_trust)
        elif result.statuses[aid] == AgentStatus.CRASH.value:
            crashed_trust.append(avg_trust)
    if succeeded_trust and crashed_trust:
        return float(np.mean(succeeded_trust) - np.mean(crashed_trust))
    return 0.0


def d2_reputation_convergence(result) -> float:
    """Placeholder — requires per-step RP traces (see logs)."""
    return 0.0


def d3_effective_belief_utilisation(result) -> float:
    """Ratio of path cells covered by the final belief map."""
    total_in = 0
    total_path = 0
    for aid in result.paths:
        bmap = result.belief_maps_final.get(aid, {})
        path = result.paths[aid]
        for pos in path:
            total_path += 1
            if pos in bmap:
                total_in += 1
    return total_in / total_path if total_path > 0 else 0.0


def d4_communication_utility(result) -> float:
    """Communication Utility Ratio = MSI × NSR."""
    return m15_map_sharing_index(result) * m1_nsr(result)


def d5_network_reach(result) -> float:
    """Fraction of fleet each agent has meaningfully contacted via trust.

    Proxy for M10 NR at single-episode level.  Returns the mean fraction
    of other agents that agent i has updated away from the uninformed prior
    (|TM_i(j) − 0.5| > 0.01).  This is NOT the paper's Noise Resilience
    slope — that is a batch metric computed in analysis/stats.py.
    """
    import numpy as np

    n = result.n_agents
    if n <= 1:
        return 1.0
    contacts: list[float] = []
    for aid, tm in result.trust_maps_final.items():
        reached = sum(1 for j, v in tm.items() if j != aid and abs(v - 0.5) > 0.01)
        contacts.append(reached / (n - 1))
    return float(np.mean(contacts))
