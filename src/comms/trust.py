"""Trust update, decay, and reputation computation.

Goal
----
Maintain per-agent trust maps TM_i and reputation maps RP_i across
episode steps.  Called once per step from CompassEnv.step() after
Hungarian detection matching provides position-error signals.

Math
----
Update  TM_i^j(t) ← clip[0,1]( TM_i^j(t-1) + α × (1 − e/e_max) )
        α = trust.learning_rate (default 0.10), e_max = trust.e_max_cells (default 1)
        → perfect match (e=0) adds +α; worst match (e=e_max) adds 0.
Decay   TM_i^j(t+1) = 0.5 + (TM_i^j(t) − 0.5) × exp(−1/MC_i)
        applied every step to all entries; decays towards neutral 0.5.
Init    TM_i^j(0) = 0.5 for i≠j;  TM_i^i = 1.0  ∀t (self-trust constant).
Rep     RP_i^k(t) = Σ_j [ TM_i^j × TM_j^k ] / Σ_j TM_i^j  (Regime B only)

Functions
---------
update_trust(agent, other_id, position_error, cfg) -> None
    Apply trust update formula for one (i, j) pair after a detection.
decay_trust(agent, neutral) -> None
    Apply exponential decay to all entries of agent.trust_map except self.
compute_reputation(agent, all_agents, neutral) -> None
    Recompute agent.reputation_map over all reachable third parties.

References
----------
outlines_2.tex §2.5 (trust model), §2.6 (reputation), §6.6 (V4 aggregation).
"""

from __future__ import annotations

import math

from env.agent import Agent
from utils.config import TrustConfig


def update_trust(
    agent: Agent,
    other_id: int,
    position_error: float,
    cfg: TrustConfig,
) -> None:
    """Update agent's trust in *other_id* based on observed position error.

    position_error: Euclidean distance (in cells) between observed and
                    reported position of *other_id*.
    """
    prev = agent.trust_map.get(other_id, cfg.neutral_prior)
    delta = cfg.learning_rate * (1.0 - min(position_error / cfg.e_max_cells, 1.0))
    agent.trust_map[other_id] = max(0.0, min(1.0, prev + delta))


def decay_trust(agent: Agent, neutral: float = 0.5) -> None:
    """Decay all trust values toward neutral (called once per step).

    Uses agent's MC (memory capacity) as the decay time constant.
    """
    mc = agent.mc_steps
    if mc <= 0:
        return
    decay_factor = math.exp(-1.0 / mc)
    for j in list(agent.trust_map.keys()):
        if j == agent.agent_id:
            continue  # self-trust stays at 1.0
        agent.trust_map[j] = neutral + (agent.trust_map[j] - neutral) * decay_factor


def compute_reputation(
    agent: Agent,
    neighbours: list[Agent],
    neutral: float = 0.5,
) -> None:
    """Transitive reputation ``RP_i^k(t)`` from trust maps (Regime B only).

    Per spec §2.6 / §3.5: the aggregation uses only the neighbours
    ``N_i(t) = {j : dist(p_i, p_j) ≤ C_r^i}`` — i.e. agents within the
    receiver's communication radius.  Previous versions iterated over
    every simulation agent, which let agents outside comms range
    influence the reputation estimate.

    Formula::

        RP_i^k(t) = Σ_{j ∈ N_i(t), j≠i} TM_i^j · TM_j^k  /  Σ TM_i^j

    Received ``RP`` payloads are deliberately NOT used here (spec
    clarification 2026-04-23): a neighbour's reputation report is a
    diagnostic (used to compute :math:`|TM_i - RP_j|` for
    :math:`M_{CRep}`), never an input into i's own reputation map.
    """
    for k in list(agent.reputation_map.keys()):
        if k == agent.agent_id:
            agent.reputation_map[k] = 1.0
            continue
        numerator = 0.0
        denominator = 0.0
        for other in neighbours:
            j = other.agent_id
            if j == agent.agent_id:
                continue
            tm_ij = agent.trust_map.get(j, neutral)
            tm_jk = other.trust_map.get(k, neutral)
            numerator += tm_ij * tm_jk
            denominator += tm_ij
        agent.reputation_map[k] = numerator / denominator if denominator > 0 else neutral
