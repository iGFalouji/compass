"""SA* wrapper with per-call latency instrumentation (M17)."""

from __future__ import annotations

import time
from typing import Optional

from planner.astar import astar


def solve_step(
    *,
    grid_size: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    belief_obstacles: set[tuple[int, int]],
    occupied: Optional[set[tuple[int, int]]] = None,
    prev_move: Optional[str] = None,
    reverse_penalty: float = 2.0,
) -> tuple[list[str], float]:
    """Run one SA* solve and return (path, elapsed_seconds)."""
    t_start = time.perf_counter()
    path = astar(
        grid_size=grid_size,
        start=start,
        goal=goal,
        belief_obstacles=belief_obstacles,
        occupied=occupied,
        prev_move=prev_move,
        reverse_penalty=reverse_penalty,
    )
    t_end = time.perf_counter()
    return path, (t_end - t_start)
