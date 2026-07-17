"""YAML-driven per-experiment sigma assignment (sample vs fixed)."""

from __future__ import annotations

from env.custom_environment import CompassEnv
from utils.config import load_config
from utils.seeds import build_episode_list, EpisodeSpec


def test_yaml_e2_fixed_e1_sample():
    cfg = load_config("configs/experiment.yaml")
    assert cfg.experiment.experiments["E2"].sigmas.assignment == "fixed"
    assert cfg.experiment.experiments["E1"].sigmas.assignment == "sample"
    assert cfg.experiment.experiments["E1"].sigmas.values == [0.0, 1.0, 2.0]


def test_bare_sigmas_list_defaults_to_sample():
    """Lists in YAML are coerced to SigmaMatrix(assignment=sample, values=...)."""
    from utils.config import ExperimentDefinition

    e = ExperimentDefinition.model_validate(
        {
            "sigmas": [0.0, 1.0],
            "conditions": [{"scenario": "S1", "regime": "A"}],
            "baseline": "Baseline-E1",
        }
    )
    assert e.sigmas.assignment == "sample"
    assert e.sigmas.values == [0.0, 1.0]


def test_env_fixed_all_agents_equal():
    cfg = load_config("configs/experiment.yaml")
    spec = EpisodeSpec(
        architecture="decentralised",
        experiment="E2",
        scenario="S3",
        regime="A",
        aggregation="SELF",
        ttl_payload=1,
        fleet_size=10,
        sigma=2.0,
        oracle_noise=0.0,
        seed_index=0,
        seed=42,
        sigma_assignment="fixed",
    )
    env = CompassEnv(cfg, spec)
    env.reset()
    sigs = [a.sigma for a in env._agents]
    assert all(s == 2.0 for s in sigs)


def test_env_sample_spread_when_sigma_positive():
    cfg = load_config("configs/experiment.yaml")
    spec = EpisodeSpec(
        architecture="decentralised",
        experiment="E1",
        scenario="S1",
        regime="A",
        aggregation="SELF",
        ttl_payload=1,
        fleet_size=10,
        sigma=2.0,
        oracle_noise=0.0,
        seed_index=0,
        seed=99,
        sigma_assignment="sample",
    )
    env = CompassEnv(cfg, spec)
    env.reset()
    sigs = [a.sigma for a in env._agents]
    assert all(0.0 <= s <= 2.0 for s in sigs)
    # With 10 independent U(0,2) draws, all equal is extremely unlikely.
    assert len(set(round(s, 8) for s in sigs)) > 1


def test_build_episode_list_carries_assignment():
    cfg = load_config("configs/experiment.yaml")
    specs = build_episode_list(cfg)
    e2 = [s for s in specs if s.experiment == "E2" and s.architecture == "decentralised"]
    assert all(s.sigma_assignment == "fixed" for s in e2)
    e1 = [s for s in specs if s.experiment == "E1" and s.architecture == "decentralised"]
    assert all(s.sigma_assignment == "sample" for s in e1)
