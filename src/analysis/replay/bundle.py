"""Dataclasses describing a loaded episode.

The in-memory representation is intentionally dataclass-with-numpy rather
than xarray or long-form pandas:

* Trust and reputation are naturally ``(N, N, T+1)`` tensors.
* Positions / headings / actions / statuses are ``(N, T+1)``.
* Fleet-level diagnostics (cum_messages, n_conflicts) are ``(T+1,)``.

All time axes include step 0 (the reset state) so that
``trajectory.positions[:, 0]`` equals :attr:`starts` — this is the
contract the loader enforces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from env.agent import DIRECTION_NAMES as _AGENT_DIRECTION_NAMES
from utils.config import AgentStatus
from utils.seeds import EpisodeSpec


# ── Canonical categorical encodings ────────────────────────────────────────────
# These module-level constants fix the integer codes used throughout the
# analysis pipeline so that NPZ caches and plotting code stay in sync.

DIRECTION_NAMES: tuple[str, ...] = tuple(_AGENT_DIRECTION_NAMES)  # 9 entries
DIRECTION_INDEX: dict[str, int] = {name: i for i, name in enumerate(DIRECTION_NAMES)}

STATUS_NAMES: tuple[str, ...] = tuple(s.value for s in AgentStatus)
STATUS_INDEX: dict[str, int] = {name: i for i, name in enumerate(STATUS_NAMES)}

ACTION_SENTINEL: int = -1  # used when a message/field is absent (e.g. pre-first-step)


@dataclass
class Trajectory:
    """Per-step, per-agent time series for a single episode.

    Parameters
    ----------
    agent_ids:
        (N,) int — ordered list of agent ids (``agent_id`` from the
        simulator, not positional index, though they coincide when the
        simulator names agents 0..N-1 in order).
    steps:
        (T+1,) int — step indices; ``steps[0] == 0`` is the reset state,
        ``steps[-1] == total_steps``.
    positions:
        (N, T+1, 2) int — ``(row, col)``.
    headings:
        (N, T+1) int8 — codes into :data:`DIRECTION_NAMES`.
    statuses:
        (N, T+1) int8 — codes into :data:`STATUS_NAMES`.
    planned_actions / resolved_actions:
        (N, T+1) int8 — codes into :data:`DIRECTION_NAMES`. Step 0 is
        :data:`ACTION_SENTINEL` because no action has yet been issued.
    colreg_fired:
        (N, T+1) bool — whether COLREG overrode the planner that step.
        Step 0 is all False.
    planner_times_s:
        (N, T+1) float32 — wall-clock planner time for the step.
    trust:
        (N, N, T+1) float32 — TM_i^j(t). Diagonal is 1.0 by spec.
        ``None`` if the log had no TM entries.
    reputation:
        (N, N, T+1) float32 — RP_i^j(t). ``None`` if Regime A and RP
        was not logged.
    cum_messages:
        (T+1,) int — cumulative message count at end of step.
    n_conflicts:
        (T+1,) int — COLREG conflicts detected that step.
    """

    agent_ids: np.ndarray
    steps: np.ndarray
    positions: np.ndarray
    headings: np.ndarray
    statuses: np.ndarray
    planned_actions: np.ndarray
    resolved_actions: np.ndarray
    colreg_fired: np.ndarray
    planner_times_s: np.ndarray
    trust: np.ndarray | None
    reputation: np.ndarray | None
    cum_messages: np.ndarray
    n_conflicts: np.ndarray

    # ── shape helpers ─────────────────────────────────────────────────────────

    @property
    def n_agents(self) -> int:
        return int(self.agent_ids.shape[0])

    @property
    def n_steps(self) -> int:
        """Number of steps **including** step 0 (so ``T+1`` in the docstring)."""
        return int(self.steps.shape[0])

    @property
    def total_steps(self) -> int:
        """Number of simulator steps (``T`` in the docstring)."""
        return max(0, self.n_steps - 1)

    # ── convenience accessors ─────────────────────────────────────────────────

    def agent_path(self, agent_id: int) -> np.ndarray:
        """Return ``(T+1, 2)`` position trace for ``agent_id``."""
        idx = self._idx_for(agent_id)
        return self.positions[idx]

    def agent_headings(self, agent_id: int) -> np.ndarray:
        idx = self._idx_for(agent_id)
        return self.headings[idx]

    def heading_strings(self, agent_id: int) -> list[str]:
        codes = self.agent_headings(agent_id)
        return [DIRECTION_NAMES[int(c)] if 0 <= int(c) < len(DIRECTION_NAMES) else "?"
                for c in codes]

    def step_displacement(self, agent_id: int) -> np.ndarray:
        """Per-step Euclidean displacement (cells); length ``T``."""
        path = self.agent_path(agent_id).astype(np.float64)
        diff = np.diff(path, axis=0)
        return np.linalg.norm(diff, axis=1)

    def _idx_for(self, agent_id: int) -> int:
        matches = np.where(self.agent_ids == agent_id)[0]
        if matches.size == 0:
            raise KeyError(f"agent_id {agent_id} not in trajectory")
        return int(matches[0])

    # ── npz round-trip ────────────────────────────────────────────────────────

    def to_npz(self, path: Path) -> None:
        """Serialise to a compressed .npz file.

        Both ``trust`` and ``reputation`` may be ``None``; we encode that
        with empty zero-dimensional arrays and a ``has_*`` flag.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "agent_ids": self.agent_ids,
            "steps": self.steps,
            "positions": self.positions,
            "headings": self.headings,
            "statuses": self.statuses,
            "planned_actions": self.planned_actions,
            "resolved_actions": self.resolved_actions,
            "colreg_fired": self.colreg_fired,
            "planner_times_s": self.planner_times_s,
            "cum_messages": self.cum_messages,
            "n_conflicts": self.n_conflicts,
            "has_trust": np.array([self.trust is not None]),
            "has_reputation": np.array([self.reputation is not None]),
        }
        if self.trust is not None:
            payload["trust"] = self.trust
        if self.reputation is not None:
            payload["reputation"] = self.reputation
        np.savez_compressed(path, **payload)

    @classmethod
    def from_npz(cls, path: Path) -> "Trajectory":
        with np.load(path, allow_pickle=False) as data:
            has_trust = bool(data["has_trust"][0])
            has_rep = bool(data["has_reputation"][0])
            return cls(
                agent_ids=data["agent_ids"].copy(),
                steps=data["steps"].copy(),
                positions=data["positions"].copy(),
                headings=data["headings"].copy(),
                statuses=data["statuses"].copy(),
                planned_actions=data["planned_actions"].copy(),
                resolved_actions=data["resolved_actions"].copy(),
                colreg_fired=data["colreg_fired"].copy(),
                planner_times_s=data["planner_times_s"].copy(),
                cum_messages=data["cum_messages"].copy(),
                n_conflicts=data["n_conflicts"].copy(),
                trust=data["trust"].copy() if has_trust else None,
                reputation=data["reputation"].copy() if has_rep else None,
            )


@dataclass
class EncounterEvent:
    """Single COLREG encounter as logged in ``encounters.log``."""

    step: int
    agent_i: int
    agent_j: int
    pos_i: tuple[int, int]
    pos_j: tuple[int, int]
    heading_i: str
    heading_j: str
    rel_heading_deg: float
    distance: float
    colreg_rule: str
    give_way: int
    original_action: str | None
    executed_action: str | None

    @classmethod
    def from_log_record(cls, rec: dict[str, Any]) -> "EncounterEvent":
        return cls(
            step=int(rec["step"]),
            agent_i=int(rec["agent_i"]),
            agent_j=int(rec["agent_j"]),
            pos_i=tuple(rec["pos_i"]),  # type: ignore[arg-type]
            pos_j=tuple(rec["pos_j"]),  # type: ignore[arg-type]
            heading_i=str(rec["heading_i"]),
            heading_j=str(rec["heading_j"]),
            rel_heading_deg=float(rec["rel_heading_deg"]),
            distance=float(rec["distance"]),
            colreg_rule=str(rec["colreg_rule"]),
            give_way=int(rec["give_way"]),
            original_action=rec.get("original_action"),
            executed_action=rec.get("executed_action"),
        )


@dataclass
class EpisodeBundle:
    """All data needed to reproduce, plot, and score a finished episode.

    :attr:`result_pkl` is the raw ``EpisodeResult`` deserialised from
    ``metrics/episode_result.pkl``; callers that want the final belief
    / trust / reputation maps should read them from there.
    """

    spec: EpisodeSpec
    condition_dir: Path
    grid_obstacle_mask: np.ndarray          # (G, G) int8
    starts: dict[int, tuple[int, int]]
    goals: dict[int, tuple[int, int]]
    trajectory: Trajectory
    encounters: list[EncounterEvent]
    metrics: dict[str, Any]
    result_pkl: Any                          # runner.episode.EpisodeResult
    # Optional per-agent metadata populated by the scenario reconstructor.
    agent_meta: dict[int, dict[str, Any]] = field(default_factory=dict)

    # ── convenience ───────────────────────────────────────────────────────────

    @property
    def tag(self) -> str:
        return self.spec.tag

    @property
    def mode(self) -> str:
        """Aggregation mode (``SELF``/``UMEAN``/``TRUST``/``REPUTATION``) or ``CBS``."""
        return "CBS" if self.spec.architecture == "cbs" else self.spec.aggregation

    @property
    def seed_group_key(self) -> tuple[str, str, int, int, float, int]:
        """Identifier shared across conditions that run on the same seed.

        ``(experiment, scenario, seed_index, fleet_size, sigma, ttl_payload)``.
        Only aggregation mode varies within a group.
        """
        return (
            self.spec.experiment,
            self.spec.scenario,
            self.spec.seed_index,
            self.spec.fleet_size,
            float(self.spec.sigma),
            self.spec.ttl_payload,
        )
