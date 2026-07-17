"""Communication layer with independent TTL and provenance.

Noise model (spec §S_i)
-----------------------
Noise σ_i is a property of the COMMUNICATION CHANNEL, not of sensing.
When agent i broadcasts message S_i it adds independent uniform integer
noise ε ~ U[-σ_int, +σ_int] (σ_int = round(σ_i)) to:

  1. Its OWN reported position  ``pos_noisy = p_i(t) + ε``
  2. Each OCCUPIED cell in the map payload (L_i or B_i): the cell key
     ``(r, c)`` is shifted to ``(r+εr, c+εc)`` independently per cell.

Free cells (value == 0) are not shifted — they carry no obstacle
information.  Static and dynamic obstacles are treated identically;
the receiver cannot distinguish the source of noise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from env.agent import Agent

HEADING_INDEX = {"N": 0, "NE": 1, "E": 2, "SE": 3, "S": 4, "SW": 5, "W": 6, "NW": 7, "stay": 0}


def _noisy_map(
    payload: dict,
    sigma_int: int,
    grid_size: int,
    rng,
) -> dict:
    """Apply U[-sigma_int, +sigma_int] position noise to every occupied cell.

    Each occupied cell (value > 0) has its (r, c) key independently
    perturbed.  Free cells (value == 0) keep their exact position —
    they carry no obstacle information so shifting them is meaningless.
    If two cells collide after perturbation, the later one wins (rare
    at small σ and sparse maps).
    """
    if sigma_int <= 0:
        return payload
    out: dict = {}
    for (r, c), val in payload.items():
        if val > 0:
            nr = max(0, min(grid_size - 1, r + int(rng.integers(-sigma_int, sigma_int + 1))))
            nc = max(0, min(grid_size - 1, c + int(rng.integers(-sigma_int, sigma_int + 1))))
            out[(nr, nc)] = val
        else:
            out[(r, c)] = val
    return out


@dataclass
class Message:
    sender_id: int
    pos_noisy: tuple[int, int]
    heading: int
    payload: dict
    tm_payload: dict[int, float]
    rp_payload: Optional[dict[int, float]]
    ttl_p: int
    ttl_tm: int
    ttl_rp: int
    provenance: set[int] = field(default_factory=set)
    hop_count: int = 0
    # The agent that originally created this message (never changes through relays).
    # Used to deduplicate multi-path deliveries: a receiver should process at most
    # one copy of each original sender's broadcast per timestep.
    origin_id: int = -1


def _in_comms_range(a: Agent, b: Agent) -> bool:
    """Check if agent *b* is within *a*'s communication radius."""
    if not a.can_communicate or a.cr_cells == 0:
        return False
    dr = a.position[0] - b.position[0]
    dc = a.position[1] - b.position[1]
    return math.sqrt(dr * dr + dc * dc) <= a.cr_cells


def broadcast(
    agent: Agent,
    regime: str,
    ttl_payload: int,
    ttl_tm: int = 1,
) -> Optional[Message]:
    if not agent.can_communicate:
        return None

    if regime == "A":
        lp = agent.current_local_perception
        if lp:
            payload = dict(lp)
        elif agent.local_history:
            payload = dict(agent.local_history[-1])
        else:
            payload = dict(agent.belief_map)
        rp_payload = None
        ttl_rp = 0
    else:
        payload = dict(agent.belief_map)
        rp_payload = dict(agent.reputation_map)
        ttl_rp = ttl_payload

    return Message(
        sender_id=agent.agent_id,
        pos_noisy=agent.position,
        heading=HEADING_INDEX.get(agent.heading, 0),
        payload=payload,
        tm_payload=dict(agent.trust_map),
        rp_payload=rp_payload,
        ttl_p=ttl_payload,
        ttl_tm=ttl_tm,
        ttl_rp=ttl_rp,
        provenance={agent.agent_id},
        origin_id=agent.agent_id,
    )


def deliver_messages(
    agents: list[Agent],
    regime: str,
    ttl_payload: int,
    ttl_tm: int = 1,
    rng: "np.random.Generator | None" = None,
    grid_size: int = 0,
) -> dict[int, list[Message]]:
    import numpy as np  # local import to avoid circular

    if rng is None:
        rng = np.random.default_rng()

    outgoing: list[Message] = []

    # 1. Each agent decides whether to broadcast.
    # Per spec §2.3 (S_i): the sender's own position in the message carries
    # uniform integer noise in [-σ_int, +σ_int] (positions only, not heading).
    for agent in agents:
        if not agent.is_active:
            continue
        if not agent.can_communicate:
            continue
        msg = broadcast(agent, regime, ttl_payload, ttl_tm)
        if msg is not None:
            sigma_int = int(round(agent.sigma))
            if sigma_int > 0 and grid_size > 0:
                # 1. Own position noise: U[-σ_int, +σ_int] per axis.
                nr = max(0, min(grid_size - 1,
                                msg.pos_noisy[0] + int(rng.integers(-sigma_int, sigma_int + 1))))
                nc = max(0, min(grid_size - 1,
                                msg.pos_noisy[1] + int(rng.integers(-sigma_int, sigma_int + 1))))
                # 2. Map payload noise: shift every occupied cell independently.
                noisy_payload = _noisy_map(msg.payload, sigma_int, grid_size, rng)
                msg = Message(
                    sender_id=msg.sender_id,
                    pos_noisy=(nr, nc),
                    heading=msg.heading,
                    payload=noisy_payload,
                    tm_payload=msg.tm_payload,
                    rp_payload=msg.rp_payload,
                    ttl_p=msg.ttl_p,
                    ttl_tm=msg.ttl_tm,
                    ttl_rp=msg.ttl_rp,
                    provenance=msg.provenance,
                    hop_count=msg.hop_count,
                )
            outgoing.append(msg)

    received: dict[int, list[Message]] = {a.agent_id: [] for a in agents}

    for msg in outgoing:
        sender = agents[msg.sender_id]
        for receiver in agents:
            if receiver.agent_id == msg.sender_id:
                continue
            if not receiver.is_active:
                continue
            if _in_comms_range(sender, receiver):
                received[receiver.agent_id].append(msg)

    if regime == "B" and ttl_payload > 1:
        # Iterative multi-hop relay: propagate messages up to ttl_payload − 1
        # additional hops.  Each iteration, receivers from the previous hop
        # forward surviving messages (ttl_p > 1) one step further.
        # Without iteration, only a single relay hop fires regardless of the
        # configured TTL value, making TTL=5 indistinguishable from TTL=2.
        frontier: dict[int, list[Message]] = {
            rcv_id: list(msgs) for rcv_id, msgs in received.items()
        }
        for _hop in range(ttl_payload - 1):
            relay_queue: list[tuple[int, Message]] = []
            for rcv_id, msgs in frontier.items():
                receiver = agents[rcv_id]
                if not receiver.can_communicate:
                    continue
                for m in msgs:
                    new_ttl_p = m.ttl_p - 1
                    if new_ttl_p <= 0:
                        continue
                    new_ttl_tm = max(0, m.ttl_tm - 1)
                    new_ttl_rp = max(0, m.ttl_rp - 1)
                    relay_msg = Message(
                        sender_id=rcv_id,
                        pos_noisy=m.pos_noisy,
                        heading=m.heading,
                        payload=m.payload,
                        tm_payload=m.tm_payload if new_ttl_tm > 0 else {},
                        rp_payload=m.rp_payload if new_ttl_rp > 0 else None,
                        ttl_p=new_ttl_p,
                        ttl_tm=new_ttl_tm,
                        ttl_rp=new_ttl_rp,
                        provenance=set(m.provenance) | {rcv_id},
                        hop_count=m.hop_count + 1,
                        origin_id=m.origin_id,  # preserve original sender
                    )
                    relay_queue.append((rcv_id, relay_msg))

            if not relay_queue:
                break

            new_frontier: dict[int, list[Message]] = {a.agent_id: [] for a in agents}
            for relay_sender_id, relay_msg in relay_queue:
                relay_sender = agents[relay_sender_id]
                for receiver in agents:
                    if receiver.agent_id == relay_sender_id:
                        continue
                    if not receiver.is_active:
                        continue
                    if _in_comms_range(relay_sender, receiver):
                        # Deduplicate on origin_id: a receiver should process
                        # at most one copy of each original sender's broadcast
                        # per timestep, regardless of the relay path taken.
                        # The old check (m.provenance == relay_msg.provenance)
                        # used path-set equality, so two different routing paths
                        # from the same origin produced different sets and both
                        # were delivered — the same noised belief map arrived
                        # multiple times, exaggerating NSR degradation in Regime B.
                        already = any(
                            m.origin_id == relay_msg.origin_id
                            for m in received[receiver.agent_id]
                        )
                        if not already:
                            received[receiver.agent_id].append(relay_msg)
                            new_frontier[receiver.agent_id].append(relay_msg)

            frontier = new_frontier
            if not any(new_frontier.values()):
                break

    # Store in agent inboxes
    for agent in agents:
        agent.inbox = received[agent.agent_id]

    return received


def count_messages_sent(agents: list[Agent], received: dict[int, list[Message]]) -> int:
    """Count total messages delivered (for COR metric)."""
    return sum(len(msgs) for msgs in received.values())
