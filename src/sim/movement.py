"""Discrete 8-direction + stay movement on the grid.

References: outlines_2.tex §2.3 (action space), §2.2 (collision).
"""

from __future__ import annotations

from env.agent import Agent, DIRECTION_DELTAS
from env.grid import Grid
from utils.config import AgentStatus


def apply_move(agent: Agent, action: str, grid: Grid) -> tuple[int, int]:
    """Compute the target cell for *action*. Returns (new_r, new_c).

    Does NOT mutate the agent; caller is responsible for updates.
    Returns current position if move is invalid (out-of-bounds or obstacle).
    """
    dr, dc = DIRECTION_DELTAS[action]
    nr, nc = agent.position[0] + dr, agent.position[1] + dc

    if not grid.is_free(nr, nc):
        return agent.position
    return (nr, nc)


def execute_moves(
    agents: list[Agent],
    actions: dict[int, str],
    grid: Grid,
) -> None:
    """Execute one synchronous step for all agents.

    Agents move simultaneously.  Collision detection is post-move:
    if two agents end up on the same cell, both are marked as CRASH.

    Inactive agents (STUCK / CRASH / SUCCESS) remain at their last position
    as physical obstacles.  An active agent that proposes to enter such a cell
    is also marked CRASH (they ran into the wreck / docked vessel).
    """
    # Positions permanently occupied by terminated agents — hard physical constraint.
    # Active agents cannot enter these cells regardless of belief-map knowledge.
    inactive_positions: set[tuple[int, int]] = {
        a.position for a in agents if not a.is_active
    }

    proposed: dict[int, tuple[int, int]] = {}

    # 1. Compute proposed positions
    for agent in agents:
        if not agent.is_active:
            proposed[agent.agent_id] = agent.position
            continue
        act = actions.get(agent.agent_id, "stay")
        proposed[agent.agent_id] = apply_move(agent, act, grid)

    # 2. Detect collisions — two active agents targeting the same cell,
    #    OR an active agent proposing to enter an inactive agent's cell.
    occupied: dict[tuple[int, int], list[int]] = {}
    for aid, pos in proposed.items():
        occupied.setdefault(pos, []).append(aid)

    collision_ids: set[int] = set()
    for pos, ids in occupied.items():
        active_ids = [aid for aid in ids if agents[aid].is_active]
        if len(active_ids) > 1:
            collision_ids.update(active_ids)

    # Active agent moves into a terminated agent's cell → crash
    for agent in agents:
        if not agent.is_active:
            continue
        new_pos = proposed[agent.agent_id]
        if new_pos != agent.position and new_pos in inactive_positions:
            collision_ids.add(agent.agent_id)

    # 3. Apply positions and record actions
    for agent in agents:
        if not agent.is_active:
            continue

        aid = agent.agent_id
        act = actions.get(aid, "stay")
        new_pos = proposed[aid]

        # Update heading from the move (if not stay)
        if act != "stay":
            agent.heading = act

        # Track reversal
        if agent.prev_move is not None and act != "stay":
            prev_dr, prev_dc = DIRECTION_DELTAS[agent.prev_move]
            curr_dr, curr_dc = DIRECTION_DELTAS[act]
            if (curr_dr == -prev_dr and curr_dc == -prev_dc
                    and (curr_dr, curr_dc) != (0, 0)):
                agent.n_reversals += 1

        agent.position = new_pos
        agent.action_history.append(act)
        agent.n_active_steps += 1
        if act != "stay":
            agent.prev_move = act

        # Mark crash
        if aid in collision_ids:
            agent.status = AgentStatus.CRASH
