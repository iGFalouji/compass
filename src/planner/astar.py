"""A*-with-stay (STA*) on an 8-connected grid with Chebyshev heuristic.

The planner operates on the agent's *perceived* obstacle map (belief map
augmented with history), NOT on the ground-truth grid.  This ensures
decentralised agents navigate based on their own knowledge only.

References: outlines_2.tex §2.3 (planner), §6.9 (reversal penalty).
"""

from __future__ import annotations

import heapq
import math
from typing import Optional

from env.agent import DIRECTION_DELTAS, DIRECTION_NAMES

# Tiny weight for the Euclidean tiebreaker added to Chebyshev.
# On a 50×50 grid the max Euclidean distance is ~70, so the tiebreaker
# contribution is < 0.007 — never large enough to change the A* optimal
# cost, but sufficient to prefer cells that are actually closer to the
# goal in straight-line distance when Chebyshev values are equal.
_EPS_TIE = 1e-4


def chebyshev(a: tuple[int, int], b: tuple[int, int]) -> float:
    """Chebyshev distance with a tiny Euclidean tiebreaker.

    Breaks Chebyshev ties toward cells that are closer to *b* in
    Euclidean distance, preventing A* from choosing anti-goal diagonals
    (e.g. SW when the goal is NW) that are Chebyshev-equal.
    """
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    return max(dr, dc) + _EPS_TIE * math.sqrt(dr * dr + dc * dc)


def _opposite(direction: str) -> Optional[str]:
    """Return the 180° opposite direction, or None for 'stay'."""
    dr, dc = DIRECTION_DELTAS.get(direction, (0, 0))
    if dr == 0 and dc == 0:
        return None
    for name, (r, c) in DIRECTION_DELTAS.items():
        if r == -dr and c == -dc:
            return name
    return None


def _build_obstacle_set(
    belief_map: dict[tuple[int, int], float],
    history: list[dict[tuple[int, int], float]],
    threshold: float = 0.5,
) -> set[tuple[int, int]]:
    """Merge current belief map with history into a set of perceived obstacles.

    A cell is treated as blocked if its occupancy probability > threshold
    in either the current belief map or any history entry.
    """
    obstacles: set[tuple[int, int]] = set()
    # Current belief
    for cell, val in belief_map.items():
        if val > threshold:
            obstacles.add(cell)
    # Augment with historical observations
    for h in history:
        for cell, val in h.items():
            if val > threshold:
                obstacles.add(cell)
    return obstacles


def astar(
    grid_size: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    belief_obstacles: set[tuple[int, int]],
    occupied: set[tuple[int, int]] | None = None,
    prev_move: str | None = None,
    reverse_penalty: float = 2.0,
    max_expansions: int = 10_000,
) -> list[str]:
    """Run A* from *start* to *goal* returning a list of action strings.

    Parameters
    ----------
    grid_size : size of the square grid (for bounds checking)
    start, goal : (row, col) tuples
    belief_obstacles : cells the agent believes are blocked (from belief map + history)
    occupied : cells currently occupied by other agents (treated as obstacles)
    prev_move : the last non-stay move direction (for reversal penalty)
    reverse_penalty : λ_rev multiplier when reversing
    max_expansions : safety cap on expanded nodes

    Returns
    -------
    list[str]  — sequence of direction names from start to goal.
                 Returns ["stay"] if start == goal or no path found.
    """
    if start == goal:
        return ["stay"]

    occ = occupied or set()
    reverse_dir = _opposite(prev_move) if prev_move else None

    # (f, g, r, c, prev_action, parent_index)
    OPEN: list[tuple[float, float, int, int, Optional[str], int]] = []
    start_h = chebyshev(start, goal)
    heapq.heappush(OPEN, (start_h, 0.0, start[0], start[1], None, -1))

    visited: dict[tuple[int, int], int] = {}
    records: list[tuple[int, int, Optional[str], int]] = []  # (r, c, action, parent)
    expansions = 0

    while OPEN and expansions < max_expansions:
        f, g, r, c, act_in, parent_idx = heapq.heappop(OPEN)

        state = (r, c)
        if state in visited:
            continue
        idx = len(records)
        records.append((r, c, act_in, parent_idx))
        visited[state] = idx
        expansions += 1

        if state == goal:
            # Reconstruct path
            path: list[str] = []
            i = idx
            while records[i][2] is not None:
                path.append(records[i][2])
                i = records[i][3]
            path.reverse()
            return path

        # Expand all 9 actions (8 moves + stay)
        for direction in DIRECTION_NAMES:
            dr, dc = DIRECTION_DELTAS[direction]
            nr, nc = r + dr, c + dc

            if direction == "stay":
                nr, nc = r, c
                step_cost = 1.0
            else:
                # Bounds check
                if not (0 <= nr < grid_size and 0 <= nc < grid_size):
                    continue
                # Check perceived obstacles (belief-based planning)
                if (nr, nc) in belief_obstacles:
                    continue
                if (nr, nc) in occ:
                    continue
                step_cost = 1.0
                # Reversal penalty
                if direction == reverse_dir:
                    step_cost *= reverse_penalty

            if (nr, nc) in visited:
                continue

            ng = g + step_cost
            nh = chebyshev((nr, nc), goal)
            heapq.heappush(OPEN, (ng + nh, ng, nr, nc, direction, idx))

    # No path found — fallback to stay
    return ["stay"]
