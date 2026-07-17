from runner.episode import run_episode
from utils.config import load_config
from utils.seeds import EpisodeSpec, _make_seed, build_episode_list
from env.custom_environment import CompassEnv
import numpy as np


def _base_spec(**overrides) -> EpisodeSpec:
    base = dict(
        architecture="decentralised",
        experiment="E1",
        scenario="S1",
        regime="A",
        aggregation="SELF",
        ttl_payload=1,
        fleet_size=5,
        sigma=0.0,
        seed_index=0,
        oracle_noise=0.0,
        seed=_make_seed("E1", 0),
    )
    base.update(overrides)
    return EpisodeSpec(**base)


def test_same_seed_reproduces_episode_state():
    cfg = load_config("configs/experiment.yaml")
    spec = _base_spec(seed=123)  # arbitrary fixed world seed for determinism check
    a = run_episode(cfg, spec)
    b = run_episode(cfg, spec)
    assert a.paths == b.paths
    assert a.statuses == b.statuses


def test_world_seed_independent_of_sigma():
    """Different σ conditions must share the same grid, starts, and goals."""
    cfg = load_config("configs/experiment.yaml")
    for sigma_a, sigma_b in [(0.0, 1.0), (0.0, 5.0), (1.0, 2.0)]:
        spec_a = _base_spec(sigma=sigma_a, fleet_size=10)
        spec_b = _base_spec(sigma=sigma_b, fleet_size=10)
        env_a = CompassEnv(cfg, spec_a)
        env_b = CompassEnv(cfg, spec_b)
        env_a.reset()
        env_b.reset()
        assert np.array_equal(env_a.grid.cells, env_b.grid.cells), \
            f"Grid mismatch for sigma={sigma_a} vs sigma={sigma_b}"
        starts_a = {a.agent_id: a.position for a in env_a._agents}
        starts_b = {a.agent_id: a.position for a in env_b._agents}
        goals_a = {a.agent_id: a.goal for a in env_a._agents}
        goals_b = {a.agent_id: a.goal for a in env_b._agents}
        assert starts_a == starts_b, f"Start mismatch for sigma={sigma_a} vs sigma={sigma_b}"
        assert goals_a == goals_b, f"Goal mismatch for sigma={sigma_a} vs sigma={sigma_b}"


def test_world_seed_independent_of_aggregation_mode():
    """SELF / UMEAN / TRUST must share the same world for the same seed_index."""
    cfg = load_config("configs/experiment.yaml")
    grids = {}
    for mode in ["SELF", "UMEAN", "TRUST"]:
        spec = _base_spec(aggregation=mode, fleet_size=10, sigma=2.0)
        env = CompassEnv(cfg, spec)
        env.reset()
        grids[mode] = (
            env.grid.cells.copy(),
            {a.agent_id: a.position for a in env._agents},
            {a.agent_id: a.goal for a in env._agents},
        )
    ref_grid, ref_starts, ref_goals = grids["SELF"]
    for mode in ["UMEAN", "TRUST"]:
        g, s, gl = grids[mode]
        assert np.array_equal(ref_grid, g), f"Grid differs for mode={mode}"
        assert ref_starts == s, f"Starts differ for mode={mode}"
        assert ref_goals == gl, f"Goals differ for mode={mode}"


def test_make_seed_independent_of_sigma_and_fleet_size():
    """_make_seed must return the same value regardless of sigma and fleet_size."""
    from utils.seeds import _make_seed
    s0 = _make_seed("E1", 7)
    assert _make_seed("E1", 7) == s0
    # Different fleet sizes / sigmas should not affect the world seed
    for sigma in [0.0, 1.0, 5.0]:
        for n in [10, 30, 60]:
            assert _make_seed("E1", 7) == s0, \
                "World seed must not depend on sigma or fleet_size"


def test_build_episode_list_shared_world_seed():
    """All conditions for the same (experiment, seed_index) share spec.seed."""
    cfg = load_config("configs/experiment.yaml")
    specs = build_episode_list(cfg)
    e1 = [s for s in specs if s.experiment == "E1"]
    by_seed_idx: dict[int, list] = {}
    for s in e1:
        by_seed_idx.setdefault(s.seed_index, []).append(s)
    for idx, group in by_seed_idx.items():
        seeds = {s.seed for s in group}
        assert len(seeds) == 1, \
            f"seed_index={idx}: multiple world seeds found: {seeds}"
