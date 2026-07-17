"""Results directory layout aligned with outlines_2 §16.

Every episode materialises the hierarchy:

    <run_root>/
      Ex_Sy_seedzzz/                              e.g. E1_S1_seed007
        N{N:02d}_sigma{s}_mode{M}_ttl{t}/         condition folder
          metrics/      metrics.parquet + optional figures
          videos/       episode.mp4  +  trail_final.png
          tensorboard/  events.out.tfevents.*
          logs/         episode.log  +  encounters.log

CBS (oracle) runs use ``modeCBS`` and ``ttlNA`` as the condition tag.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from utils.seeds import EpisodeSpec


@dataclass(frozen=True)
class EpisodeDirs:
    """Handles to the four leaf directories of one condition folder."""

    condition: Path
    metrics: Path
    videos: Path
    tensorboard: Path
    logs: Path


def _sigma_tag(value: float) -> str:
    iv = int(value)
    return f"sigma{iv}" if float(iv) == float(value) else f"sigma{value}"


def condition_folder_name(spec: EpisodeSpec) -> str:
    """N{N:02d}_sigma{s}_mode{M}_ttl{t} (CBS -> modeCBS + ttlNA)."""
    n = f"N{spec.fleet_size:02d}"
    # CBS uses oracle_noise; decentralised uses sigma.
    sigma_val = spec.oracle_noise if spec.architecture == "cbs" else spec.sigma
    mode = "CBS" if spec.architecture == "cbs" else spec.aggregation
    ttl = "ttlNA" if spec.architecture == "cbs" else f"ttl{spec.ttl_payload}"
    return f"{n}_{_sigma_tag(float(sigma_val))}_mode{mode}_{ttl}"


def episode_folder_name(spec: EpisodeSpec) -> str:
    """Ex_Sy_seedzzz (seedzzz is 3-digit zero-padded seed_index)."""
    return f"{spec.experiment}_{spec.scenario}_seed{spec.seed_index:03d}"


def episode_dirs(
    run_root: Path | str, spec: EpisodeSpec, *, create: bool = True
) -> EpisodeDirs:
    """Build (and optionally create) the four leaf directories for *spec*."""
    root = Path(run_root)
    cond = root / episode_folder_name(spec) / condition_folder_name(spec)
    dirs = EpisodeDirs(
        condition=cond,
        metrics=cond / "metrics",
        videos=cond / "videos",
        tensorboard=cond / "tensorboard",
        logs=cond / "logs",
    )
    if create:
        for d in (dirs.metrics, dirs.videos, dirs.tensorboard, dirs.logs):
            d.mkdir(parents=True, exist_ok=True)
    return dirs
