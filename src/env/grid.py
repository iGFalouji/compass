"""50×50 discrete grid with seeded obstacle generation.

References: outlines_2.tex §2.4 (grid, obstacles, seeded generation).
"""

from __future__ import annotations

import numpy as np

# Cell values
CELL_FREE = 0
CELL_OBSTACLE = 1


class Grid:
    """Square grid world with static obstacles."""

    __slots__ = ("size", "cells", "_rng")

    def __init__(self, size: int, obstacle_density: float, rng: np.random.Generator):
        self.size = size
        self._rng = rng
        self.cells = np.zeros((size, size), dtype=np.int8)
        self._place_obstacles(obstacle_density)

    # ── obstacle placement ─────────────────────────────────────────────────

    def _place_obstacles(self, density: float) -> None:
        """Randomly place obstacles at the given density."""
        n_total = self.size * self.size
        n_obstacles = int(n_total * density)
        # Flat indices, no replacement
        indices = self._rng.choice(n_total, size=n_obstacles, replace=False)
        rows, cols = np.divmod(indices, self.size)
        self.cells[rows, cols] = CELL_OBSTACLE

    # ── queries ────────────────────────────────────────────────────────────

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.size and 0 <= c < self.size

    def is_free(self, r: int, c: int) -> bool:
        return self.in_bounds(r, c) and self.cells[r, c] == CELL_FREE

    def free_cells(self) -> list[tuple[int, int]]:
        """Return list of all free (r, c) positions."""
        rs, cs = np.where(self.cells == CELL_FREE)
        return list(zip(rs.tolist(), cs.tolist()))

    def n_free(self) -> int:
        return int(np.sum(self.cells == CELL_FREE))

    # ── start / goal generation ────────────────────────────────────────────

    def sample_positions(self, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
        """Sample *n* distinct free cells. Used for starts and goals."""
        free = self.free_cells()
        if len(free) < n:
            raise ValueError(f"Not enough free cells ({len(free)}) for {n} agents")
        indices = rng.choice(len(free), size=n, replace=False)
        return [free[i] for i in indices]

    def clear_cell(self, r: int, c: int) -> None:
        """Ensure a cell is free (used to guarantee starts/goals are valid)."""
        if self.in_bounds(r, c):
            self.cells[r, c] = CELL_FREE
