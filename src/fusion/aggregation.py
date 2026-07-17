"""Belief-map fusion: four aggregation strategies.

Goal
----
Fuse the agent's local perception with received messages into a single
belief map B_i(t).  Supports four independently-variable aggregation
modes (experiment variable V4).  Called from CompassEnv.step() after
message delivery.

Modes
-----
SELF          B_i = L_i(t)  — ignore all received payloads entirely.
SELF_OCCLUDED B_i = L_i(t) ∪ UMEAN of peer cells NOT in L_i(t).
              Motivation: SELF misses obstacles that peers see but the
              agent's own FoV cone cannot (occluded cells). This mode
              preserves ground-truth accuracy for own-FoV cells while
              adding peer-observed occupancy for truly invisible regions.
UMEAN         B_i = weighted mean with all sources weighted equally.
TRUST         B_i = trust-weighted mean using TM_i^j as source weights.
REPUTATION    B_i = blended trust–reputation weighted mean:
              w_j = λ×TM_i^j + (1-λ)×RP_i^j  (Regime B only;
              falls back to TRUST in Regime A where rep is not computed).

Functions
---------
_merge_maps(maps, weights) -> dict
    Internal: compute weighted average over a list of belief dicts.
fuse_belief(agent, local_perception, messages, mode) -> dict
    Main entry point: dispatch to correct fusion strategy and return
    the fused belief map {cell: occupancy_probability}.
update_belief_history(agent, belief) -> None
    Append current belief to agent.belief_history; cap at MC_i steps.
update_local_history(agent, local) -> None
    Append raw local perception to agent.local_history; cap at MC_i steps.

References
----------
outlines_2.tex §4 (aggregation strategies), §4.4 (REPUTATION blend), §6.6 (V4).
"""

from __future__ import annotations

import math

from env.agent import Agent
from comms.channel import Message
from utils.config import AggregationMode

# Blending factor for REPUTATION mode: λ×TM + (1-λ)×RP (§4.4)
REPUTATION_BLEND_LAMBDA = 0.5


def _merge_maps(
    base: dict[tuple[int, int], float],
    incoming: dict[tuple[int, int], float],
    weight: float = 1.0,
    counts: dict[tuple[int, int], float] | None = None,
) -> None:
    """Accumulate weighted values into *base* and track weights in *counts*."""
    for cell, val in incoming.items():
        if cell in base:
            base[cell] += val * weight
            if counts is not None:
                counts[cell] += weight
        else:
            base[cell] = val * weight
            if counts is not None:
                counts[cell] = weight


def fuse_belief(
    agent: Agent,
    local_perception: dict[tuple[int, int], float],
    messages: list[Message],
    mode: AggregationMode,
) -> dict[tuple[int, int], float]:
    """Fuse local perception with received messages into belief map B_i(t).

    Returns the fused belief map.
    """
    if mode == AggregationMode.SELF:
        return dict(local_perception)

    if mode == AggregationMode.SELF_OCCLUDED:
        # Own FoV cells are always ground-truth; keep them unchanged.
        fused: dict[tuple[int, int], float] = dict(local_perception)
        # Accumulate peer-reported cells that are outside this agent's FoV
        # (i.e. cells NOT in local_perception — occluded or beyond the cone).
        occ_acc: dict[tuple[int, int], float] = {}
        occ_cnt: dict[tuple[int, int], int] = {}
        for msg in messages:
            if agent.agent_id in msg.provenance:
                continue  # skip own relayed messages
            for cell, val in msg.payload.items():
                if cell not in local_perception:
                    occ_acc[cell] = occ_acc.get(cell, 0.0) + val
                    occ_cnt[cell] = occ_cnt.get(cell, 0) + 1
        # Uniform mean over all senders that reported each occluded cell.
        for cell, acc in occ_acc.items():
            fused[cell] = acc / occ_cnt[cell]
        return fused

    # Start with own perception weighted by self-trust (always 1.0)
    fused: dict[tuple[int, int], float] = {}
    counts: dict[tuple[int, int], float] = {}
    _merge_maps(fused, local_perception, weight=1.0, counts=counts)

    for msg in messages:
        origin = msg.sender_id
        if agent.agent_id in msg.provenance:
            # Regime-B idempotency guard: avoid re-using own contributions.
            continue

        if mode == AggregationMode.UMEAN:
            w = 1.0
        elif mode == AggregationMode.TRUST:
            w = agent.trust_map.get(origin, 0.5)
        elif mode == AggregationMode.REPUTATION:
            # §4.4: blended score w_j = λ×TM_i^j + (1-λ)×RP_i^j
            tm = agent.trust_map.get(origin, 0.5)
            rp = agent.reputation_map.get(origin, 0.5)
            lam = REPUTATION_BLEND_LAMBDA
            w = lam * tm + (1.0 - lam) * rp
        else:
            w = 1.0

        _merge_maps(fused, msg.payload, weight=w, counts=counts)

    # Normalise: divide accumulated values by accumulated weights
    for cell in fused:
        if counts.get(cell, 0) > 0:
            fused[cell] /= counts[cell]

    return fused


def update_belief_history(agent: Agent, belief: dict[tuple[int, int], float]) -> None:
    """Push new belief onto the agent's FIFO history (bounded by MC_i)."""
    agent.belief_history.append(belief)
    if len(agent.belief_history) > agent.mc_steps:
        agent.belief_history.pop(0)


def update_local_history(agent: Agent, perception: dict[tuple[int, int], float]) -> None:
    """Push new local perception onto the agent's local FIFO (bounded by MC_i)."""
    agent.local_history.append(perception)
    if len(agent.local_history) > agent.mc_steps:
        agent.local_history.pop(0)


# ── §4.5: per-neighbour state fusion (position + heading) ────────────────

HEADING_NAMES = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def fuse_neighbour_state(
    agent: Agent,
    local_detections: list[tuple[int, tuple[int, int]]],
    messages: list[Message],
    mode: AggregationMode,
) -> dict[int, dict]:
    """Fuse per-neighbour (position, heading) estimates per §4.5.

    Parameters
    ----------
    agent : receiver.
    local_detections : ``[(other_id, (r, c)), ...]`` from sense_agents.
    messages : all inbound messages this step.
    mode : one of SELF / UMEAN / TRUST / REPUTATION.

    Returns
    -------
    dict ``{neighbour_id → {"position": (r, c), "heading_idx": int,
                            "n_sources": int, "weight_sum": float}}``.

    SELF uses only ``local_detections``; the other modes weight those
    detections at ``w_self=1.0`` and each inbound message at the
    appropriate per-mode weight, identical to :func:`fuse_belief`.
    """
    accum_pos: dict[int, list[tuple[float, float, float]]] = {}   # [(r, c, w)]
    accum_head: dict[int, list[tuple[int, float]]] = {}            # [(head_idx, w)]

    def _push_pos(nid: int, pos: tuple[int, int], w: float) -> None:
        accum_pos.setdefault(nid, []).append((float(pos[0]), float(pos[1]), w))

    def _push_head(nid: int, head_idx: int, w: float) -> None:
        accum_head.setdefault(nid, []).append((int(head_idx), w))

    for nid, pos in local_detections:
        _push_pos(nid, pos, 1.0)

    if mode != AggregationMode.SELF:
        for msg in messages:
            if agent.agent_id in msg.provenance:
                continue
            origin = msg.sender_id
            if mode == AggregationMode.UMEAN:
                w = 1.0
            elif mode == AggregationMode.TRUST:
                w = agent.trust_map.get(origin, 0.5)
            elif mode == AggregationMode.REPUTATION:
                tm = agent.trust_map.get(origin, 0.5)
                rp = agent.reputation_map.get(origin, 0.5)
                w = REPUTATION_BLEND_LAMBDA * tm + (1.0 - REPUTATION_BLEND_LAMBDA) * rp
            else:
                w = 1.0
            _push_pos(origin, msg.pos_noisy, w)
            _push_head(origin, msg.heading, w)

    out: dict[int, dict] = {}
    for nid, entries in accum_pos.items():
        w_sum = sum(w for _, _, w in entries) or 1e-9
        r_bar = sum(r * w for r, _, w in entries) / w_sum
        c_bar = sum(c * w for _, c, w in entries) / w_sum
        head_entries = accum_head.get(nid, [])
        if head_entries:
            votes = [0.0] * 8
            for h_idx, w in head_entries:
                votes[h_idx % 8] += w
            head_idx = int(max(range(8), key=lambda i: votes[i]))
        else:
            head_idx = 0
        out[nid] = {
            "position": (int(round(r_bar)), int(round(c_bar))),
            "heading_idx": head_idx,
            "n_sources": len(entries),
            "weight_sum": w_sum,
        }
    return out
