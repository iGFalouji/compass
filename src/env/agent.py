"""Agent archetype dataclass and per-step state.

References: outlines_2.tex §2.1 (archetypes), §2.2 (status q_i(t)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from utils.config import AgentStatus, ArchetypeConfig


# 8 compass directions + stay  (row_delta, col_delta)
# N=up (row decreases), E=right (col increases)
DIRECTION_DELTAS: dict[str, tuple[int, int]] = {
    "N":  (-1,  0),
    "NE": (-1,  1),
    "E":  ( 0,  1),
    "SE": ( 1,  1),
    "S":  ( 1,  0),
    "SW": ( 1, -1),
    "W":  ( 0, -1),
    "NW": (-1, -1),
    "stay": (0, 0),
}

DIRECTION_NAMES = list(DIRECTION_DELTAS.keys())   # 9 actions
MOVE_DIRECTIONS = DIRECTION_NAMES[:8]              # 8 compass moves (no stay)


def heading_to_delta(heading: str) -> tuple[int, int]:
    return DIRECTION_DELTAS[heading]


def delta_to_heading(dr: int, dc: int) -> str:
    for name, (r, c) in DIRECTION_DELTAS.items():
        if r == dr and c == dc:
            return name
    return "stay"


@dataclass
class Agent:
    """Per-agent runtime state.  One instance per agent per episode."""

    agent_id: int
    archetype_id: str                # "A1", "A5", "A7"
    archetype: ArchetypeConfig

    # Position & heading
    position: tuple[int, int] = (0, 0)
    heading: str = "N"
    goal: tuple[int, int] = (0, 0)

    # Status (q_i(t))
    status: AgentStatus = AgentStatus.ACTIVE

    # Noise (σ_i): assigned per-scenario, not per-archetype
    sigma: float = 0.0

    # Action history (for stuck detection and reversal tracking)
    action_history: list[str] = field(default_factory=list)

    # Belief map: dict mapping (r, c) → belief value
    # Initialised empty; built each step from sensing + fusion
    belief_map: dict[tuple[int, int], float] = field(default_factory=dict)

    # Full local perception L_i(t) = static obstacles + detected dynamic agents.
    # Updated each step; used as Regime A broadcast payload and fuse_belief input.
    # (Distinct from local_history which stores static-only observations per spec §2.2)
    current_local_perception: dict[tuple[int, int], float] = field(default_factory=dict)

    # Trust map: TM_i^j(t) for all known agents j
    trust_map: dict[int, float] = field(default_factory=dict)

    # Reputation map: RP_i^j(t) — populated in Regime B only
    reputation_map: dict[int, float] = field(default_factory=dict)

    # Local perception history (FIFO of length MC_i) — static layers
    local_history: list[dict[tuple[int, int], float]] = field(default_factory=list)

    # Fused belief history (FIFO of length MC_i) — static layers
    belief_history: list[dict[tuple[int, int], float]] = field(default_factory=list)

    # Per-neighbour fused state (§4.5): {other_id → {position, heading_idx, ...}}
    fused_neighbours: dict = field(default_factory=dict)

    # Communication inbox/outbox
    inbox: list = field(default_factory=list)
    outbox: list = field(default_factory=list)

    # Step at which agent left ACTIVE state (for metrics)
    termination_step: Optional[int] = None

    # Previous move direction (for reversal detection)
    prev_move: Optional[str] = None

    # Counters
    n_reversals: int = 0
    n_active_steps: int = 0
    planner_times: list[float] = field(default_factory=list)

    # ── helpers ────────────────────────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        return self.status == AgentStatus.ACTIVE

    @property
    def fov_deg(self) -> int:
        return self.archetype.fov_deg

    @property
    def dov_cells(self) -> int:
        return self.archetype.dov_cells

    @property
    def cr_cells(self) -> int:
        return self.archetype.cr_cells

    @property
    def mc_steps(self) -> int:
        return self.archetype.mc_steps

    @property
    def can_communicate(self) -> bool:
        return self.archetype.comms

    @property
    def encounter_radius_cells(self) -> int:
        return int(getattr(self.archetype, "encounter_radius_cells", 3))

    @property
    def render_colour(self) -> str:
        return getattr(self.archetype, "colour", "#888888")

    @property
    def render_polygon(self) -> str:
        return getattr(self.archetype, "polygon", "triangle")

    def init_trust(self, all_agent_ids: list[int], neutral_prior: float) -> None:
        """Initialise trust map: TM_i^i = 1.0, TM_i^j = neutral_prior."""
        for j in all_agent_ids:
            self.trust_map[j] = 1.0 if j == self.agent_id else neutral_prior
        # Reputation starts at neutral
        for j in all_agent_ids:
            self.reputation_map[j] = neutral_prior


def _heading_toward_goal(
    start: tuple[int, int], goal: tuple[int, int],
) -> str:
    """Return the 8-compass heading from *start* toward *goal*."""
    dr = goal[0] - start[0]   # positive = south (row increases downward)
    dc = goal[1] - start[1]   # positive = east
    if dr == 0 and dc == 0:
        return "N"
    # atan2(-dr, dc): east=0, north=+pi/2  (same convention as sensors.py)
    angle = math.atan2(-dr, dc)
    # Round to nearest 45° and map to compass name
    idx = round(angle / (math.pi / 4)) % 8
    _COMPASS_8 = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    return _COMPASS_8[idx]


def create_agents_from_scenario(
    scenario_composition: list[str],
    archetypes: dict[str, ArchetypeConfig],
    starts: list[tuple[int, int]],
    goals: list[tuple[int, int]],
    sigma_override: float | None,
) -> list[Agent]:
    """Factory: create Agent list for an episode from scenario spec."""
    agents = []
    for i, arch_id in enumerate(scenario_composition):
        arch = archetypes[arch_id]
        agent = Agent(
            agent_id=i,
            archetype_id=arch_id,
            archetype=arch,
            position=starts[i],
            heading=_heading_toward_goal(starts[i], goals[i]),
            goal=goals[i],
            sigma=sigma_override if sigma_override is not None else 0.0,
        )
        agents.append(agent)
    return agents
