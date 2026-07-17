"""Seed matrix and episode accounting aligned to outlines_2 E1–E5 / S1–S9."""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass

from utils.config import CompassConfig, ExperimentDefinition


@dataclass(frozen=True)
class EpisodeSpec:
    """Immutable specification for a single episode run."""

    architecture: str  # "decentralised" | "cbs"
    experiment: str  # E1..E5
    scenario: str  # S1..S9 or Baseline-E*
    regime: str  # "A" | "B" | "--"
    aggregation: str  # SELF|UMEAN|TRUST|REPUTATION|CBS
    ttl_payload: int  # 1|5 or 0 for CBS
    fleet_size: int  # N from experiment.fleet_sizes
    sigma: float  # condition σ (max for ``sample``; common value for ``fixed``)
    oracle_noise: float  # cbs planning noise
    seed_index: int  # 0..seeds_per_condition-1
    seed: int  # shared across matched conditions
    # ``sample`` → per-agent U(0, σ); ``fixed`` → all agents = σ.  See ``SigmaMatrix``.
    sigma_assignment: str = "sample"

    @property
    def scenario_key(self) -> str:
        """Resolve the config scenario key for this spec (maps Baseline-E* → S*)."""
        return resolve_scenario_key(self.scenario)

    @property
    def tag(self) -> str:
        n = f"N{self.fleet_size:02d}"
        ttl = f"ttl{self.ttl_payload}" if self.ttl_payload > 0 else "ttlNA"
        return (
            f"{self.experiment}_{self.scenario}_seed{self.seed_index:03d}"
            f"_{n}_sigma{int(self.sigma)}_mode{self.aggregation}_{ttl}"
        )


_BASELINE_TO_SCENARIO: dict[str, str] = {
    "Baseline-E1": "S1",
    "Baseline-E2": "S3",
    "Baseline-E3": "S5",
    "Baseline-E4": "S7",
    "Baseline-E5": "S9",
}


def resolve_scenario_key(scenario: str) -> str:
    """Map a scenario name to its config key (Baseline-E* → S*, others pass through)."""
    return _BASELINE_TO_SCENARIO.get(scenario, scenario)


def _make_seed(experiment: str, seed_idx: int) -> int:
    """World seed: fixed for (experiment, seed_index) across ALL conditions.

    Aggregation mode, TTL, fleet size, and sigma are intentionally excluded —
    they are experimental knobs that must NOT change the map or agent placements.
    """
    key = f"{experiment}|{seed_idx}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _derive_child_seed(parent: int, tag: str) -> int:
    """Derive a deterministic child seed from *parent* and a distinguishing *tag*.

    Used to split the world RNG into independent streams for grid generation,
    composition expansion, and start/goal placement so that varying fleet size
    does not contaminate the grid seed (and vice-versa).
    """
    key = f"{parent}|{tag}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _make_episode_seed(
    experiment: str, sigma: float, fleet_size: int, seed_idx: int
) -> int:
    """Episode-dynamics seed: reproducible for (experiment, σ, N, seed_index).

    Used for per-agent σ sampling and in-episode randomness (sensing noise).
    Aggregation mode and TTL are excluded so mode/TTL comparisons see identical
    noise realisations.
    """
    key = f"ep|{experiment}|{sigma}|{fleet_size}|{seed_idx}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def _append_decentralised(
    episodes: list[EpisodeSpec],
    *,
    experiment: str,
    scenario: str,
    regime: str,
    modes: list[str],
    ttls: list[int],
    fleet_sizes: list[int],
    sigmas: list[float],
    sigma_assignment: str,
    n_seeds: int,
) -> None:
    for mode, ttl, n, sigma, si in itertools.product(
        modes, ttls, fleet_sizes, sigmas, range(n_seeds)
    ):
        episodes.append(
            EpisodeSpec(
                architecture="decentralised",
                experiment=experiment,
                scenario=scenario,
                regime=regime,
                aggregation=mode,
                ttl_payload=ttl,
                fleet_size=n,
                sigma=sigma,
                oracle_noise=0.0,
                seed_index=si,
                seed=_make_seed(experiment, si),
                sigma_assignment=sigma_assignment,
            )
        )


def _append_cbs(
    episodes: list[EpisodeSpec],
    *,
    experiment: str,
    baseline_name: str,
    fleet_sizes: list[int],
    sigmas: list[float],
    sigma_assignment: str,
    n_seeds: int,
) -> None:
    for n, sigma, si in itertools.product(fleet_sizes, sigmas, range(n_seeds)):
        episodes.append(
            EpisodeSpec(
                architecture="cbs",
                experiment=experiment,
                scenario=baseline_name,
                regime="--",
                aggregation="CBS",
                ttl_payload=0,
                fleet_size=n,
                sigma=sigma,
                oracle_noise=sigma,
                seed_index=si,
                seed=_make_seed(experiment, si),
                sigma_assignment=sigma_assignment,
            )
        )


def _resolve_modes_ttls(
    cfg: CompassConfig,
    regime: str,
    ex_def: ExperimentDefinition,
) -> tuple[list[str], list[int]]:
    """Modes and TTL list for a decentralised condition."""
    if ex_def.aggregation_modes is not None:
        modes = list(ex_def.aggregation_modes)
    else:
        agg = cfg.experiment.aggregation_modes
        modes = list(agg.regime_a if regime == "A" else agg.regime_b)
    if ex_def.ttl_payloads is not None:
        ttls = list(ex_def.ttl_payloads)
    else:
        ttl = cfg.experiment.ttl_payloads
        ttls = list(ttl.regime_a if regime == "A" else ttl.regime_b)
    return modes, ttls


def build_episode_list(cfg: CompassConfig) -> list[EpisodeSpec]:
    """Build the full episode matrix from ``cfg.experiment.experiments``."""
    episodes: list[EpisodeSpec] = []
    seeds = cfg.experiment.seeds_per_condition
    fleet_sizes = cfg.experiment.fleet_sizes

    for ex_id, ex_def in cfg.experiment.experiments.items():
        smx = ex_def.sigmas
        assign = smx.assignment
        sigma_vals = smx.values
        for cond in ex_def.conditions:
            modes, ttls = _resolve_modes_ttls(cfg, cond.regime, ex_def)
            _append_decentralised(
                episodes,
                experiment=ex_id,
                scenario=cond.scenario,
                regime=cond.regime,
                modes=modes,
                ttls=ttls,
                fleet_sizes=fleet_sizes,
                sigmas=sigma_vals,
                sigma_assignment=assign,
                n_seeds=seeds,
            )
        _append_cbs(
            episodes,
            experiment=ex_id,
            baseline_name=ex_def.baseline,
            fleet_sizes=fleet_sizes,
            sigmas=sigma_vals,
            sigma_assignment="fixed",
            n_seeds=seeds,
        )
    return episodes


def filter_episodes(
    specs: list[EpisodeSpec],
    experiments: list[str] | None = None,
    scenarios: list[str] | None = None,
    regimes: list[str] | None = None,
    aggregations: list[str] | None = None,
    ttls: list[int] | None = None,
    fleet_sizes: list[int] | None = None,
    sigmas: list[float] | None = None,
    seed_indices: list[int] | None = None,
) -> list[EpisodeSpec]:
    result = specs
    if experiments is not None:
        result = [s for s in result if s.experiment in experiments]
    if scenarios is not None:
        result = [s for s in result if s.scenario in scenarios]
    if regimes is not None:
        result = [s for s in result if s.regime in regimes]
    if aggregations is not None:
        result = [s for s in result if s.aggregation in aggregations]
    if ttls is not None:
        result = [s for s in result if s.ttl_payload in ttls]
    if fleet_sizes is not None:
        result = [s for s in result if s.fleet_size in fleet_sizes]
    if sigmas is not None:
        result = [s for s in result if s.sigma in sigmas]
    if seed_indices is not None:
        result = [s for s in result if s.seed_index in seed_indices]
    return result
