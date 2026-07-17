"""Thin planner adapter between SA* and CBS path encodings."""

from __future__ import annotations

from env.agent import DIRECTION_DELTAS


def actions_to_positions(
    start: tuple[int, int], actions: list[str]
) -> list[tuple[int, int]]:
    path = [start]
    r, c = start
    for action in actions:
        dr, dc = DIRECTION_DELTAS.get(action, (0, 0))
        r, c = r + dr, c + dc
        path.append((r, c))
    return path


def positions_to_actions(path: list[tuple[int, int]]) -> list[str]:
    if len(path) < 2:
        return ["stay"]
    inverse = {v: k for k, v in DIRECTION_DELTAS.items()}
    actions: list[str] = []
    for (r0, c0), (r1, c1) in zip(path[:-1], path[1:]):
        actions.append(inverse.get((r1 - r0, c1 - c0), "stay"))
    return actions
