"""Smoke tests for the offline episode-replay loader.

These tests rely on the ``E4_S7_seed020 / N05 / sigma0 / modeSELF / ttl1``
condition from the shipped ``results/experiments/20260423-163338`` run.
They assert structural properties (shapes, ids, index alignment) rather
than specific numerical values so they remain stable across re-runs of
the simulator.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from analysis.replay import (
    EpisodeBundle,
    Trajectory,
    load_episode,
    load_group,
    reconstruct_scenario,
)
from analysis.replay.scenario import scenario_from_bundle
from utils.config import load_config

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = REPO_ROOT / "results" / "experiments" / "20260423-163338"


@pytest.fixture(scope="module")
def cfg():
    return load_config(REPO_ROOT / "configs" / "experiment.yaml")


@pytest.fixture(scope="module")
def condition_dir() -> Path:
    d = (
        RUN_ROOT
        / "E4_S7_seed020"
        / "N05_sigma0_modeSELF_ttl1"
    )
    if not d.exists():
        pytest.skip(f"results fixture missing: {d}")
    return d


def test_load_episode_shapes(condition_dir):
    b = load_episode(condition_dir, use_cache=False)
    assert isinstance(b, EpisodeBundle)
    t: Trajectory = b.trajectory

    T_plus_1 = t.steps.shape[0]
    N = t.agent_ids.shape[0]

    assert t.positions.shape == (N, T_plus_1, 2)
    assert t.headings.shape == (N, T_plus_1)
    assert t.statuses.shape == (N, T_plus_1)
    assert t.planned_actions.shape == (N, T_plus_1)
    assert t.resolved_actions.shape == (N, T_plus_1)
    assert t.cum_messages.shape == (T_plus_1,)
    assert np.array_equal(t.steps, np.arange(T_plus_1))
    # final steps in paths should match the path stored in the pkl snapshot
    for aid in t.agent_ids.tolist():
        path_ref = np.asarray(b.result_pkl.paths[int(aid)])
        path_loaded = t.agent_path(int(aid))
        assert path_loaded.shape == path_ref.shape
        assert np.array_equal(path_loaded, path_ref)


def test_load_group_same_world(condition_dir):
    group = load_group(
        RUN_ROOT,
        experiment="E4",
        scenario="S7",
        seed_index=20,
        fleet_size=5,
        sigma=0.0,
        ttl=1,
        modes=["SELF", "UMEAN", "TRUST"],
        use_cache=False,
    )
    assert len(group) == 3
    ref = group["SELF"]
    for mode, b in group.items():
        assert b.starts == ref.starts, f"start mismatch in mode {mode}"
        assert b.goals == ref.goals, f"goal mismatch in mode {mode}"
        assert np.array_equal(b.grid_obstacle_mask, ref.grid_obstacle_mask), (
            f"grid mismatch in mode {mode}"
        )


def test_scenario_reconstruction_matches_pkl(cfg, condition_dir):
    b = load_episode(condition_dir, use_cache=False)
    strict = reconstruct_scenario(b.spec, cfg)
    from_pkl = scenario_from_bundle(b, cfg)

    assert strict.starts == from_pkl.starts == b.starts
    assert strict.goals == from_pkl.goals == b.goals
    assert strict.grid_obstacle_mask.shape == b.grid_obstacle_mask.shape
    assert np.array_equal(strict.grid_obstacle_mask, b.grid_obstacle_mask)


def test_cache_roundtrip(tmp_path, condition_dir):
    """``Trajectory.to_npz``/``from_npz`` preserves every field."""
    b1 = load_episode(condition_dir, use_cache=False)
    cache = tmp_path / "trajectory.npz"
    b1.trajectory.to_npz(cache)
    t2 = type(b1.trajectory).from_npz(cache)
    assert np.array_equal(t2.positions, b1.trajectory.positions)
    assert np.array_equal(t2.headings, b1.trajectory.headings)
    assert np.array_equal(t2.agent_ids, b1.trajectory.agent_ids)
    assert np.array_equal(t2.steps, b1.trajectory.steps)
    assert np.array_equal(t2.cum_messages, b1.trajectory.cum_messages)
    assert (t2.trust is None) == (b1.trajectory.trust is None)
    if b1.trajectory.trust is not None:
        assert np.array_equal(t2.trust, b1.trajectory.trust)
