"""Offline replay and episode-bundle loading.

This package reconstructs a fully-typed, in-memory view of a finished
episode (or a group of episodes) **without re-running the simulator**.
It joins the static snapshot in ``metrics/episode_result.pkl`` with the
per-step time series in ``logs/episode.log`` and ``logs/encounters.log``
to produce an :class:`EpisodeBundle` that the metrics, plotting code,
and similarity tools can all consume.

Typical usage
-------------

    from analysis.replay import load_episode, load_group

    # single condition
    bundle = load_episode(
        Path("results/experiments/20260423-163338/"
             "E4_S7_seed020/N05_sigma0_modeSELF_ttl1")
    )

    # same seed, varying aggregation mode (the canonical comparison)
    group = load_group(
        run_root=Path("results/experiments/20260423-163338"),
        experiment="E4", scenario="S7", seed_index=20,
        fleet_size=5, sigma=0.0, ttl=1,
        modes=["SELF", "UMEAN", "TRUST"],
    )
"""

from analysis.replay.bundle import (
    DIRECTION_INDEX,
    DIRECTION_NAMES,
    STATUS_INDEX,
    STATUS_NAMES,
    EncounterEvent,
    EpisodeBundle,
    Trajectory,
)
from analysis.replay.loader import (
    load_episode,
    load_group,
    load_run,
    iter_condition_dirs,
)
from analysis.replay.scenario import (
    ScenarioContext,
    reconstruct_scenario,
)

__all__ = [
    "DIRECTION_INDEX",
    "DIRECTION_NAMES",
    "STATUS_INDEX",
    "STATUS_NAMES",
    "EncounterEvent",
    "EpisodeBundle",
    "Trajectory",
    "ScenarioContext",
    "iter_condition_dirs",
    "load_episode",
    "load_group",
    "load_run",
    "reconstruct_scenario",
]
