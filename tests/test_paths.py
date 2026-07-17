"""Validate the outlines_2 §16 results layout."""

from __future__ import annotations

from pathlib import Path

from runner.paths import (
    condition_folder_name,
    episode_dirs,
    episode_folder_name,
)
from utils.seeds import EpisodeSpec


def _spec_dec(**kw) -> EpisodeSpec:
    base = dict(
        architecture="decentralised",
        experiment="E1", scenario="S1", regime="A",
        aggregation="TRUST", ttl_payload=5,
        fleet_size=20, sigma=2.0, oracle_noise=0.0,
        seed_index=7, seed=123,
    )
    base.update(kw)
    return EpisodeSpec(**base)


def _spec_cbs(**kw) -> EpisodeSpec:
    base = dict(
        architecture="cbs",
        experiment="E1", scenario="Baseline-E1", regime="--",
        aggregation="CBS", ttl_payload=0,
        fleet_size=50, sigma=1.0, oracle_noise=1.0,
        seed_index=3, seed=42,
    )
    base.update(kw)
    return EpisodeSpec(**base)


def test_condition_and_episode_folder_names():
    s = _spec_dec()
    assert episode_folder_name(s) == "E1_S1_seed007"
    assert condition_folder_name(s) == "N20_sigma2_modeTRUST_ttl5"


def test_cbs_folder_uses_modecbs_ttlna():
    s = _spec_cbs()
    assert episode_folder_name(s) == "E1_Baseline-E1_seed003"
    assert condition_folder_name(s) == "N50_sigma1_modeCBS_ttlNA"


def test_episode_dirs_creates_full_tree(tmp_path: Path):
    s = _spec_dec(seed_index=0, fleet_size=5, sigma=0.0, aggregation="SELF", ttl_payload=1)
    dirs = episode_dirs(tmp_path, s)
    for d in (dirs.metrics, dirs.videos, dirs.tensorboard, dirs.logs):
        assert d.is_dir()
    # Exact shape
    rel = dirs.condition.relative_to(tmp_path)
    assert rel.parts == ("E1_S1_seed000", "N05_sigma0_modeSELF_ttl1")
