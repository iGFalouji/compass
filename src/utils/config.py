"""Pydantic v2 configuration loader for COMPASS experiments.

Reads configs/experiment.yaml and validates parameters against outlines_2.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ── Enums ──────────────────────────────────────────────────────────────────────

class AggregationMode(str, Enum):
    SELF = "SELF"
    SELF_OCCLUDED = "SELF_OCCLUDED"  # SELF + peer cells outside own FoV (§10, bug fix)
    UMEAN = "UMEAN"
    TRUST = "TRUST"
    REPUTATION = "REPUTATION"


class Regime(str, Enum):
    A = "A"
    B = "B"


class AgentStatus(str, Enum):
    ACTIVE = "active"
    SUCCESS = "success"
    CRASH = "crash"
    STUCK = "stuck"


# ── Sub-models ─────────────────────────────────────────────────────────────────

class EnvironmentConfig(BaseModel):
    grid_size: int = Field(50, ge=5)
    cell_resolution_m: float = Field(20.0, gt=0)
    obstacle_density: float = Field(0.10, ge=0.0, le=1.0)
    episode_horizon: int = Field(200, ge=1)


class ArchetypeConfig(BaseModel):
    name: str
    fov_deg: int = Field(ge=1, le=360)
    dov_cells: int = Field(ge=1)
    cr_cells: int = Field(ge=0)
    mc_steps: int = Field(ge=1)
    comms: bool
    # COLREG encounter region radius (cells).  Used by conflict detection
    # and by the renderer to draw the transparent colour zone.  §6.9.
    encounter_radius_cells: int = Field(3, ge=1)
    # Render properties (moved here from hard-coded constants in the renderer).
    colour: str = "#888888"
    polygon: str = "triangle"  # one of: triangle | square | diamond | circle


class ScenarioConfig(BaseModel):
    """Scenario definition with a probabilistic archetype composition.

    ``composition`` maps each archetype id to its appearance probability.
    For each agent slot in the fleet, an archetype is drawn from this
    distribution, so the realised count varies stochastically with seed
    while the *expected* mix is fixed.  Probabilities must be
    non-negative and sum to 1.0 (within 1e-6).  Archetypes with zero
    probability may be omitted or listed as ``0.0`` for clarity.
    """

    name: str
    composition: dict[str, float]
    sigma_override: Optional[float] = None

    @field_validator("composition")
    @classmethod
    def _check_composition(cls, v: dict[str, float]) -> dict[str, float]:
        valid = {"A1", "A5", "A7"}
        for arch, prob in v.items():
            if arch not in valid:
                raise ValueError(
                    f"Unknown archetype '{arch}'; must be one of {valid}"
                )
            if prob < 0.0:
                raise ValueError(
                    f"Archetype '{arch}' probability must be >= 0, got {prob}"
                )
        total = sum(v.values())
        if total <= 0.0:
            raise ValueError("composition probabilities sum to 0; at least one must be > 0")
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"composition probabilities must sum to 1.0 (got {total:.6f})"
            )
        return v


class TrustConfig(BaseModel):
    learning_rate: float = Field(0.10, gt=0, le=1.0)
    neutral_prior: float = Field(0.5, ge=0, le=1.0)
    self_trust: float = Field(1.0, ge=0, le=1.0)
    e_max_cells: float = Field(1.0, gt=0)


class HungarianConfig(BaseModel):
    delta_max_cells: float = Field(2.0, gt=0)


class PlannerConfig(BaseModel):
    reverse_penalty_factor: float = Field(2.0, ge=1.0)
    heuristic: str = "chebyshev"


class TerminationConfig(BaseModel):
    stuck_patience: int = Field(20, ge=1)


class RegimeACommsConfig(BaseModel):
    ttl_payload: int = Field(1, ge=1)


class RegimeBCommsConfig(BaseModel):
    ttl_payload_levels: list[int] = [1, 5]


class CommunicationConfig(BaseModel):
    ttl_tm: int = Field(1, ge=1)
    regime_a: RegimeACommsConfig = RegimeACommsConfig()
    regime_b: RegimeBCommsConfig = RegimeBCommsConfig()


_VALID_MODE = {"SELF", "SELF_OCCLUDED", "UMEAN", "TRUST", "REPUTATION"}


class AggregationModesByRegime(BaseModel):
    """Default fusion modes for Regime A vs B (decentralised conditions)."""

    regime_a: list[str] = Field(
        default_factory=lambda: ["SELF", "UMEAN", "TRUST"]
    )
    regime_b: list[str] = Field(
        default_factory=lambda: ["SELF", "UMEAN", "TRUST", "REPUTATION"]
    )

    @field_validator("regime_a", "regime_b")
    @classmethod
    def _valid_modes(cls, v: list[str]) -> list[str]:
        for m in v:
            if m not in _VALID_MODE:
                raise ValueError(
                    f"Unknown aggregation mode '{m}'; must be one of {_VALID_MODE}"
                )
        return v


class TtlPayloadsByRegime(BaseModel):
    """TTL payload levels tried for Regime A (single hop) vs B (multi-hop)."""

    regime_a: list[int] = Field(default_factory=lambda: [1])
    regime_b: list[int] = Field(default_factory=lambda: [1, 5])

    @field_validator("regime_a", "regime_b")
    @classmethod
    def _ttl_ge1(cls, v: list[int]) -> list[int]:
        for t in v:
            if t < 1:
                raise ValueError("ttl payload must be >= 1")
        return v


class SigmaMatrix(BaseModel):
    """How each σ condition is applied to agents in *decentralised* runs.

    * ``sample`` — each agent gets an independent draw
      :math:`\\sigma_i \\sim \\mathcal{U}(0, \\sigma_{\\text{condition}})`.
    * ``fixed`` — every agent uses the same :math:`\\sigma_{\\text{condition}}`
      (used for e.g. E2 high-noise block).

    Oracle (CBS) rows ignore this for per-agent sensing; the field is still
    stored on :class:`EpisodeSpec` for traceability.
    """

    assignment: Literal["sample", "fixed"] = "sample"
    values: list[float] = Field(..., min_length=1)

    @field_validator("values")
    @classmethod
    def _values_ok(cls, v: list[float]) -> list[float]:
        if not v:
            raise ValueError("sigmas.values must be non-empty")
        return v


class ExperimentCondition(BaseModel):
    """One decentralised scenario × regime cell in the paper matrix."""

    scenario: str
    regime: str  # "A" | "B"

    @field_validator("regime")
    @classmethod
    def _regime_letter(cls, v: str) -> str:
        u = v.strip().upper()
        if u not in ("A", "B"):
            raise ValueError("regime must be 'A' or 'B' for decentralised runs")
        return u


class ExperimentDefinition(BaseModel):
    """All decentralised + CBS conditions for one experiment id (E1..E5)."""

    sigmas: SigmaMatrix
    conditions: list[ExperimentCondition] = Field(..., min_length=1)
    baseline: str  # e.g. Baseline-E1 — CBS oracle rows use this as ``scenario``
    aggregation_modes: list[str] | None = None
    """If set, use these modes for *every* decentralised condition in this
    experiment (overrides :class:`AggregationModesByRegime`).  E5 uses ``[SELF]``."""

    ttl_payloads: list[int] | None = None
    """If set, use these TTL levels for *every* decentralised condition
    (overrides :class:`TtlPayloadsByRegime`).  E5 uses ``[1]``."""

    @field_validator("aggregation_modes")
    @classmethod
    def _opt_modes(
        cls, v: list[str] | None
    ) -> list[str] | None:
        if v is None:
            return None
        for m in v:
            if m not in _VALID_MODE:
                raise ValueError(f"Unknown aggregation mode '{m}'")
        return v

    @field_validator("ttl_payloads")
    @classmethod
    def _opt_ttl(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        for t in v:
            if t < 1:
                raise ValueError("ttl payload must be >= 1")
        return v

    @field_validator("sigmas", mode="before")
    @classmethod
    def _coerce_sigmas_list(cls, v: Any) -> Any:
        # Backward compat: bare list => sample across those σ levels
        if isinstance(v, list):
            return {"assignment": "sample", "values": v}
        return v


class ExperimentConfig(BaseModel):
    """Runner matrix: seed replication, fleet sizes, regime defaults, and E1–E5 block."""

    seeds_per_condition: int = Field(25, ge=1)
    fleet_sizes: list[int] = Field(default_factory=lambda: [10, 30, 60])
    aggregation_modes: AggregationModesByRegime = Field(
        default_factory=AggregationModesByRegime
    )
    ttl_payloads: TtlPayloadsByRegime = Field(default_factory=TtlPayloadsByRegime)
    experiments: dict[str, ExperimentDefinition] = Field(
        ...,
        min_length=1,
        description="E1..E5 keys → conditions + baselines; consumed by build_episode_list",
    )


class OracleConfig(BaseModel):
    timeout_s: float = Field(300.0, gt=0)


class SafetyConfig(BaseModel):
    d_enc_cells: int = Field(3, ge=1)
    d_safe_cells: int = Field(2, ge=1)


class LoggingConfig(BaseModel):
    level: str = "WARNING"
    format: str = "jsonl"


class RunnerConfig(BaseModel):
    """Parallel-execution controls.

    Precedence (highest first):
      1. ``--n-workers / -j`` CLI flag.
      2. ``runner.n_workers`` (absolute) in YAML / runner_matrix.yaml.
      3. ``runner.cpu_percent * os.cpu_count()`` (floor 1).
      4. Default: all cores (``cpu_percent=1.0``).

    ``n_workers_cap`` is applied after (2)/(3) to protect shared hosts.
    """

    n_workers: Optional[int] = Field(default=None, ge=1)
    cpu_percent: float = Field(1.0, gt=0.0, le=1.0)
    n_workers_cap: Optional[int] = Field(default=None, ge=1)
    output_dir: str = "results"
    tensorboard: bool = True
    subdir: str = "experiments"
    render: bool = True

    def resolve_workers(self, cli_override: Optional[int] = None) -> int:
        """Compute the effective worker count following documented precedence."""
        import os
        if cli_override is not None and cli_override >= 1:
            return cli_override
        if self.n_workers is not None:
            effective = self.n_workers
        else:
            cpu = max(1, os.cpu_count() or 1)
            effective = max(1, int(cpu * self.cpu_percent))
        if self.n_workers_cap is not None:
            effective = min(effective, self.n_workers_cap)
        return max(1, effective)


# ── Root config ────────────────────────────────────────────────────────────────

class CompassConfig(BaseModel):
    environment: EnvironmentConfig
    archetypes: dict[str, ArchetypeConfig]
    scenarios: dict[str, ScenarioConfig]
    trust: TrustConfig
    hungarian: HungarianConfig
    planner: PlannerConfig
    termination: TerminationConfig
    communication: CommunicationConfig
    experiment: ExperimentConfig
    oracle: OracleConfig
    safety: SafetyConfig
    logging: LoggingConfig = LoggingConfig()
    runner: RunnerConfig = RunnerConfig()

    @model_validator(mode="after")
    def _experiment_scenarios_exist(self) -> "CompassConfig":
        for _ex_id, ex_def in self.experiment.experiments.items():
            for cond in ex_def.conditions:
                if cond.scenario not in self.scenarios:
                    raise ValueError(
                        f"Unknown scenario id '{cond.scenario}' in experiment matrix"
                    )
        return self


# ── Loader ─────────────────────────────────────────────────────────────────────

_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiment.yaml"


def load_config(path: Path | str | None = None) -> CompassConfig:
    """Load and validate the experiment configuration from a YAML file."""
    cfg_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    with open(cfg_path) as f:
        raw = yaml.safe_load(f)
    return CompassConfig.model_validate(raw)
