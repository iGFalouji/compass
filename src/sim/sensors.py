"""Discrete FoV/DoV sensing on the grid with optional Gaussian noise.

References: outlines_2.tex §2.5 (sensor cone), §2.7 (σ noise).
"""

from __future__ import annotations

import math

import numpy as np

from env.agent import Agent, DIRECTION_DELTAS
from env.grid import Grid, CELL_OBSTACLE


# Heading → angle in radians (0 = East, CCW positive)
_HEADING_ANGLE: dict[str, float] = {
    "E":  0.0,
    "NE": math.pi / 4,
    "N":  math.pi / 2,
    "NW": 3 * math.pi / 4,
    "W":  math.pi,
    "SW": -3 * math.pi / 4,
    "S":  -math.pi / 2,
    "SE": -math.pi / 4,
    "stay": 0.0,  # default facing East if stationary
}


def _angle_diff(a: float, b: float) -> float:
    """Signed angular difference wrapped to (-π, π]."""
    d = a - b
    return (d + math.pi) % (2 * math.pi) - math.pi


def compute_fov_cells(
    position: tuple[int, int],
    heading: str,
    fov_deg: int,
    dov_cells: int,
    grid_size: int,
) -> list[tuple[int, int]]:
    """Return grid cells within the agent's FoV cone."""
    r0, c0 = position
    half_fov = math.radians(fov_deg) / 2.0
    heading_angle = _HEADING_ANGLE.get(heading, 0.0)

    cells: list[tuple[int, int]] = []
    for dr in range(-dov_cells, dov_cells + 1):
        for dc in range(-dov_cells, dov_cells + 1):
            if dr == 0 and dc == 0:
                cells.append((r0, c0))
                continue
            dist = math.sqrt(dr * dr + dc * dc)
            if dist > dov_cells:
                continue
            # Grid angle: dc=East, -dr=North  (row increases downward)
            angle = math.atan2(-dr, dc)
            if abs(_angle_diff(angle, heading_angle)) <= half_fov:
                nr, nc = r0 + dr, c0 + dc
                if 0 <= nr < grid_size and 0 <= nc < grid_size:
                    cells.append((nr, nc))
    return cells


def sense_local(
    agent: Agent,
    grid: Grid,
    rng: np.random.Generator,
) -> dict[tuple[int, int], float]:
    """Produce the local perception map L_i(t).

    Each cell in the FoV cone is observed with ground-truth accuracy.
    Noise (σ_i) is NOT applied here — per spec §2.3 and §S_i, noise
    is part of the communication channel (applied in channel.py when
    the message is broadcast), not the sensing process itself.
    Own sensors always return the true occupancy label.
    """
    fov_cells = compute_fov_cells(
        agent.position, agent.heading,
        agent.fov_deg, agent.dov_cells, grid.size,
    )

    perception: dict[tuple[int, int], float] = {}
    for (r, c) in fov_cells:
        perception[(r, c)] = float(grid.cells[r, c] == CELL_OBSTACLE)

    return perception


def sense_agents(
    agent: Agent,
    all_agents: list[Agent],
    grid: Grid,
    rng: np.random.Generator,
) -> list[tuple[int, tuple[int, int]]]:
    """Detect other agents within FoV. Returns list of (agent_id, true_position).

    Returns the exact (ground-truth) positions of all other agents inside
    the FoV cone.  Noise is NOT applied here — per spec §S_i, position
    noise is added to the broadcast message in channel.py, not during
    local sensing.  An agent always knows the true position of what it
    can directly see.
    """
    fov_cells_set = set(compute_fov_cells(
        agent.position, agent.heading,
        agent.fov_deg, agent.dov_cells, grid.size,
    ))

    detections: list[tuple[int, tuple[int, int]]] = []
    for other in all_agents:
        if other.agent_id == agent.agent_id:
            continue
        # Include inactive agents (crashed/succeeded ships are still physical obstacles)
        if other.position in fov_cells_set:
            detections.append((other.agent_id, other.position))

    return detections
