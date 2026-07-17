"""Reproduce the initial state (map + agent placements) of any episode.

Two independent reconstruction paths are provided:

* :func:`scenario_from_bundle` — cheap: uses the fields already
  snapshot inside ``episode_result.pkl`` (grid mask, starts, goals).
  Adds archetype / FoV / DoV / Cr / MC metadata by looking up the
  scenario composition from ``CompassConfig``.
* :func:`reconstruct_scenario` — strict: re-seeds a fresh
  :class:`env.grid.Grid` and re-runs the placement sampler. This is
  the check that proves grid + starts + goals are deterministic from
  ``spec.seed`` and does **not** step the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from analysis.replay.bundle import EpisodeBundle
from utils.config import CompassConfig, load_config
from utils.seeds import EpisodeSpec, _derive_child_seed, _make_episode_seed


@dataclass
class ScenarioContext:
    """Static geometry + per-agent metadata at t=0."""

    spec: EpisodeSpec
    grid_size: int
    grid_obstacle_mask: np.ndarray         # (G, G) int8
    agent_ids: list[int]
    archetypes: list[str]                  # e.g. ["A1","A5","A7",...]
    starts: dict[int, tuple[int, int]]
    goals: dict[int, tuple[int, int]]
    headings_initial: dict[int, str]       # 8-compass
    sigmas: dict[int, float]
    per_agent: dict[int, dict[str, Any]] = field(default_factory=dict)

    def agent_meta(self, agent_id: int) -> dict[str, Any]:
        return self.per_agent.get(int(agent_id), {})


def _scenario_key(spec: EpisodeSpec) -> str:
    return spec.scenario_key


def _expand_composition(
    template: dict[str, float],
    fleet_size: int,
    rng: np.random.Generator,
    randomise_slots: bool,
) -> list[str]:
    """Mirror of :func:`env.custom_environment._expand_composition`.

    Replicated here (not imported) to keep the replay layer free of
    pettingzoo / gym side-effects on import.  Must consume the RNG in
    exactly the same way as the simulator so that reconstruction from
    a stored seed yields the same archetype slots.
    """
    del randomise_slots  # probabilistic sampling already randomises slots
    if fleet_size <= 0:
        return []
    archetypes = list(template.keys())
    weights = np.array([float(template[a]) for a in archetypes], dtype=float)
    total = float(weights.sum())
    if total <= 0.0:
        raise ValueError("Composition probabilities sum to 0; cannot sample agents")
    probs = weights / total
    indices = rng.choice(len(archetypes), size=fleet_size, p=probs)
    return [archetypes[int(i)] for i in indices]


def reconstruct_scenario(
    spec: EpisodeSpec,
    cfg: CompassConfig | None = None,
    *,
    config_path: Path | str | None = None,
) -> ScenarioContext:
    """Strict reconstruction: rebuild grid + placements from seed only.

    Does NOT import :mod:`pettingzoo` / :mod:`gymnasium`; the grid is
    built directly from :class:`env.grid.Grid` and the placement sampler
    is re-run on a fresh RNG. This guarantees identical bits to what the
    simulator did at ``reset()``.
    """
    from env.grid import Grid  # local import to keep module light

    if cfg is None:
        cfg = load_config(config_path)

    # Mirror the three independent child streams used in CompassEnv.reset().
    world_seed = spec.seed  # = _make_seed(experiment, seed_index)
    grid_rng = np.random.default_rng(_derive_child_seed(world_seed, "grid"))
    comp_rng = np.random.default_rng(
        _derive_child_seed(world_seed, f"comp|{spec.fleet_size}")
    )
    pos_rng = np.random.default_rng(
        _derive_child_seed(world_seed, f"pos|{spec.fleet_size}")
    )

    grid = Grid(
        cfg.environment.grid_size,
        cfg.environment.obstacle_density,
        grid_rng,
    )

    scen_key = _scenario_key(spec)
    scen_cfg = cfg.scenarios[scen_key]
    randomise = spec.experiment in {"E3", "E4"}
    composition = _expand_composition(
        scen_cfg.composition, spec.fleet_size, comp_rng, randomise_slots=randomise
    )
    n = len(composition)

    starts_list = grid.sample_positions(n, pos_rng)
    goals_list = grid.sample_positions(n, pos_rng)
    for pos in starts_list + goals_list:
        grid.clear_cell(*pos)

    # sigma assignment mirrors env.custom_environment.reset(): episode RNG.
    ep_rng = np.random.default_rng(
        _make_episode_seed(spec.experiment, spec.sigma, spec.fleet_size, spec.seed_index)
    )
    per_agent_sigma: dict[int, float] = {}
    base_sigma = (
        scen_cfg.sigma_override if scen_cfg.sigma_override is not None else 0.0
    )
    sigma_val = float(spec.sigma)
    is_oracle = spec.architecture == "cbs" or spec.aggregation in {"ORACLE", "CBS"}
    for aid in range(n):
        if is_oracle:
            per_agent_sigma[aid] = base_sigma
        elif spec.experiment == "E2":
            per_agent_sigma[aid] = sigma_val
        elif sigma_val <= 0:
            per_agent_sigma[aid] = 0.0
        else:
            per_agent_sigma[aid] = float(ep_rng.uniform(0.0, sigma_val))

    starts = {i: tuple(starts_list[i]) for i in range(n)}
    goals = {i: tuple(goals_list[i]) for i in range(n)}
    archetypes = list(composition)

    # Headings use the same convention as env.agent._heading_toward_goal.
    import math

    _COMPASS_8 = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    headings_initial: dict[int, str] = {}
    for i in range(n):
        sr, sc = starts[i]
        gr, gc = goals[i]
        dr, dc = gr - sr, gc - sc
        if dr == 0 and dc == 0:
            headings_initial[i] = "N"
        else:
            angle = math.atan2(-dr, dc)
            idx = round(angle / (math.pi / 4)) % 8
            headings_initial[i] = _COMPASS_8[idx]

    per_agent: dict[int, dict[str, Any]] = {}
    for i, arch_id in enumerate(archetypes):
        arch = cfg.archetypes[arch_id]
        per_agent[i] = {
            "archetype_id": arch_id,
            "fov_deg": arch.fov_deg,
            "dov_cells": arch.dov_cells,
            "cr_cells": arch.cr_cells,
            "mc_steps": arch.mc_steps,
            "comms": arch.comms,
            "encounter_radius_cells": getattr(arch, "encounter_radius_cells", 3),
            "colour": getattr(arch, "colour", "#888888"),
            "polygon": getattr(arch, "polygon", "triangle"),
            "sigma": per_agent_sigma[i],
        }

    return ScenarioContext(
        spec=spec,
        grid_size=cfg.environment.grid_size,
        grid_obstacle_mask=grid.cells.copy(),
        agent_ids=list(range(n)),
        archetypes=archetypes,
        starts=starts,
        goals=goals,
        headings_initial=headings_initial,
        sigmas=per_agent_sigma,
        per_agent=per_agent,
    )


def scenario_from_bundle(
    bundle: EpisodeBundle,
    cfg: CompassConfig | None = None,
    *,
    config_path: Path | str | None = None,
) -> ScenarioContext:
    """Cheap reconstruction that trusts the bundle's snapshot.

    Uses the grid mask, starts, and goals already stored in
    ``episode_result.pkl``; only the archetype metadata is re-derived
    from ``CompassConfig``. Useful when the pkl is available but you
    don't want to pay the :func:`Grid` rebuild cost.
    """
    if cfg is None:
        cfg = load_config(config_path)

    spec = bundle.spec
    n = bundle.trajectory.n_agents
    scen_key = _scenario_key(spec)
    scen_cfg = cfg.scenarios[scen_key]
    # Use the composition child RNG — same stream used in CompassEnv.reset()
    # and reconstruct_scenario().  No need to "advance past grid placement"
    # because each world component now has its own independent child seed.
    comp_rng = np.random.default_rng(
        _derive_child_seed(spec.seed, f"comp|{spec.fleet_size}")
    )
    randomise = spec.experiment in {"E3", "E4"}
    composition = _expand_composition(
        scen_cfg.composition, spec.fleet_size, comp_rng, randomise_slots=randomise
    )
    composition = composition[:n]

    per_agent: dict[int, dict[str, Any]] = {}
    for i, arch_id in enumerate(composition):
        arch = cfg.archetypes[arch_id]
        per_agent[i] = {
            "archetype_id": arch_id,
            "fov_deg": arch.fov_deg,
            "dov_cells": arch.dov_cells,
            "cr_cells": arch.cr_cells,
            "mc_steps": arch.mc_steps,
            "comms": arch.comms,
            "encounter_radius_cells": getattr(arch, "encounter_radius_cells", 3),
            "colour": getattr(arch, "colour", "#888888"),
            "polygon": getattr(arch, "polygon", "triangle"),
        }

    headings_initial = {
        int(aid): bundle.trajectory.heading_strings(int(aid))[0]
        for aid in bundle.trajectory.agent_ids.tolist()
    }

    return ScenarioContext(
        spec=spec,
        grid_size=bundle.grid_obstacle_mask.shape[0] if bundle.grid_obstacle_mask.size else cfg.environment.grid_size,
        grid_obstacle_mask=bundle.grid_obstacle_mask,
        agent_ids=list(bundle.trajectory.agent_ids.tolist()),
        archetypes=list(composition),
        starts=dict(bundle.starts),
        goals=dict(bundle.goals),
        headings_initial=headings_initial,
        sigmas={i: per_agent[i].get("sigma", 0.0) for i in range(n)},
        per_agent=per_agent,
    )
