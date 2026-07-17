"""Full COLREG rule set (13/14/15 + fallback) with tie-break cascade.

Give-way decision (spec §6.9)
-----------------------------
* **Rule 15 — Crossing**: the vessel with the other on its *starboard*
  side gives way (keeps clear).  Implemented by
  :func:`encounter.is_on_starboard`: if ``b`` is on ``a``'s starboard,
  ``a`` yields; otherwise ``b`` yields.

* **Rule 14 — Head-On**: both vessels alter course to starboard.  Both
  enter the cascade with a starboard90 preference so the conflict is
  resolved by one of them finding a free starboard cell.

* **Rule 13 — Overtaking**: the overtaking vessel (approaching from
  astern) keeps out of the way regardless of any Rule 14/15 signal.

* **Fallback**: when no rule applies (e.g. parallel tracks, identical
  headings but paths cross due to lateral convergence) the vessel with
  the **smaller** ``agent_id`` keeps clear.  This matches the spec
  clarification 2026-04-23 (previous code used ``max(agent_id)``).

Cascade (spec §6.9)
-------------------
``starboard90 → starboard45 → port45 → stay``.  Note SA* alone can also
produce a stay (Rule 8(e)) during replanning; the cascade's final
``stay`` is therefore always a safe terminator.
"""

from __future__ import annotations

from env.agent import Agent, DIRECTION_DELTAS
from planner.colreg.encounter import (
    classify_rule,
    encounter_radius_between,
    is_on_starboard,
    is_overtaker,
    within_encounter_region,
)

ORDER = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]


def _rotate(direction: str, steps_clockwise: int) -> str:
    if direction == "stay":
        return "stay"
    idx = ORDER.index(direction)
    return ORDER[(idx + steps_clockwise) % 8]


def cascade_direction(
    planned: str,
    occupied_cells: set[tuple[int, int]],
    agent_pos: tuple[int, int],
    grid_size: int,
) -> tuple[str, list[str]]:
    """Iterate the starboard90 → starboard45 → port45 → stay cascade.

    Returns ``(chosen_action, labels_tried)``.  "stay" is always safe
    (Rule 8(e)) and always returned when every deflection is blocked.
    """
    cascade = [
        ("starboard90", _rotate(planned, 2)),
        ("starboard45", _rotate(planned, 1)),
        ("port45", _rotate(planned, -1)),
        ("stay", "stay"),
    ]
    tried: list[str] = []
    for label, action in cascade:
        tried.append(label)
        if action == "stay":
            return "stay", tried
        dr, dc = DIRECTION_DELTAS[action]
        nr, nc = agent_pos[0] + dr, agent_pos[1] + dc
        if 0 <= nr < grid_size and 0 <= nc < grid_size and (nr, nc) not in occupied_cells:
            return action, tried
    return "stay", tried


def _give_way_agent(a: Agent, b: Agent) -> tuple[list[int], str]:
    """Pick the give-way vessel(s) using full COLREG geometry.

    Returns ``(give_way_ids, rule_label)``.  Rule 14 returns *both*
    agent ids (both must alter to starboard); every other rule returns
    a single give-way id.
    """
    rule = classify_rule(a, b)
    if rule == "Rule13_Overtaking":
        if is_overtaker(a, b):
            return ([a.agent_id], rule)
        if is_overtaker(b, a):
            return ([b.agent_id], rule)
        return ([min(a.agent_id, b.agent_id)], "Fallback_Index")
    if rule == "Rule14_HeadOn":
        # Both alter to starboard.
        return ([a.agent_id, b.agent_id], rule)
    if rule == "Rule15_Crossing":
        if is_on_starboard(a, b):
            return ([a.agent_id], rule)
        if is_on_starboard(b, a):
            return ([b.agent_id], rule)
        return ([min(a.agent_id, b.agent_id)], "Fallback_Index")
    # Fallback: smaller id yields (§6.9 clarification).
    return ([min(a.agent_id, b.agent_id)], "Fallback_Index")


def resolve_colreg(
    agents: list[Agent],
    planned_actions: dict[int, str],
    grid_size: int,
    return_conflicts: bool = False,
) -> "dict[int, str] | tuple[dict[int, str], list[tuple[int, int]]]":
    """Resolve conflicts in one pass using full Rule 13/14/15 geometry.

    A conflict is any of:
    * Next-step position collision.
    * Pair already within the joint encounter radius (proactive).

    The give-way vessel (per :func:`_give_way_agent`) runs the cascade;
    stand-on vessels keep their planned action.
    """
    resolved = dict(planned_actions)
    active = [a for a in agents if a.is_active]
    planned_pos: dict[int, tuple[int, int]] = {}
    for agent in active:
        action = planned_actions.get(agent.agent_id, "stay")
        dr, dc = DIRECTION_DELTAS.get(action, (0, 0))
        planned_pos[agent.agent_id] = (agent.position[0] + dr, agent.position[1] + dc)

    give_way_set: set[int] = set()
    conflict_pairs: list[tuple[int, int]] = []
    agents_by_id: dict[int, Agent] = {a.agent_id: a for a in active}

    for i, a in enumerate(active):
        for b in active[i + 1 :]:
            next_collision = planned_pos[a.agent_id] == planned_pos[b.agent_id]
            inside_encounter = within_encounter_region(a, b)
            if not (next_collision or inside_encounter):
                continue
            conflict_pairs.append((a.agent_id, b.agent_id))
            gw_ids, _ = _give_way_agent(a, b)
            for gid in gw_ids:
                give_way_set.add(gid)

    occupied = {planned_pos[a.agent_id] for a in active if a.agent_id not in give_way_set}
    # Process give-way agents in deterministic order (by id).
    for gid in sorted(give_way_set):
        agent = agents_by_id[gid]
        new_action, _ = cascade_direction(
            planned_actions.get(gid, "stay"),
            occupied, agent.position, grid_size,
        )
        resolved[gid] = new_action
        dr, dc = DIRECTION_DELTAS.get(new_action, (0, 0))
        occupied.add((agent.position[0] + dr, agent.position[1] + dc))

    if return_conflicts:
        return resolved, conflict_pairs
    return resolved
