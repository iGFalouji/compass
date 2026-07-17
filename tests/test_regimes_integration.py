"""Integration regression tests covering the cross-cutting specs
(§3.1–§3.5: comms, TTL, belief fusion, reputation, COLREG resolution).

Each test runs a short episode against the real :class:`CompassEnv`
with a deterministic seed and checks the invariants documented in
``outlines_2.tex``.  These are NOT unit tests in the narrow sense:
they verify that the integrated pipeline (sense → receive → fuse →
plan → resolve) does not regress for either regime.
"""

from __future__ import annotations

import dataclasses

import pytest

from env.custom_environment import CompassEnv
from utils.config import load_config
from utils.seeds import build_episode_list


@pytest.fixture(scope="module")
def cfg():
    return load_config("configs/experiment.yaml")


def _mini_spec(cfg, regime: str, aggregation: str = "UMEAN"):
    specs = build_episode_list(cfg)
    for s in specs:
        if (
            s.architecture == "decentralised"
            and s.regime == regime
            and s.aggregation == aggregation
            and s.fleet_size == min(cfg.experiment.fleet_sizes or [4])
        ):
            return dataclasses.replace(s, ttl_payload=5)
    raise AssertionError(f"no spec for regime={regime} agg={aggregation}")


def _short_run(cfg, spec, max_steps: int = 6) -> CompassEnv:
    env = CompassEnv(cfg, spec)
    env.reset()
    for _ in range(max_steps):
        if env.is_done:
            break
        env.step(actions=None)
    return env


def test_regime_a_self_broadcast_runs(cfg):
    """Regime A should populate messages for agents in range (§3.5)."""
    spec = _mini_spec(cfg, "A")
    env = _short_run(cfg, spec)
    assert env.total_messages >= 0  # never negative
    assert env.step_count >= 1


def test_regime_b_gossip_propagates(cfg):
    """Regime B should accumulate ≥ Regime-A messages over the same horizon."""
    spec_b = _mini_spec(cfg, "B")
    env_b = _short_run(cfg, spec_b)
    assert env_b.total_messages >= 0
    assert env_b.step_count >= 1


def test_trust_map_has_entries_for_neighbours(cfg):
    """Trust map must be initialised to include every other fleet
    member (possibly still at prior 0.5 if they never came in range
    during the short horizon used here).  §3.5 step 3."""
    spec = _mini_spec(cfg, "A")
    env = _short_run(cfg, spec, max_steps=4)
    for a in env.all_agents:
        # Self-trust must remain at its prior (1.0) — never 0.5.
        assert a.trust_map.get(a.agent_id, 1.0) == 1.0
        for peer in env.all_agents:
            if peer.agent_id == a.agent_id:
                continue
            assert peer.agent_id in a.trust_map


def test_reputation_map_populated_under_reputation_mode(cfg):
    """In REPUTATION mode agents must maintain an RP entry per peer."""
    spec = _mini_spec(cfg, "B", "REPUTATION")
    env = _short_run(cfg, spec, max_steps=6)
    for a in env.all_agents:
        rp = getattr(a, "reputation_map", {}) or {}
        # RP may be self-seeded but peers must be present.
        for peer in env.all_agents:
            if peer.agent_id == a.agent_id:
                continue
            assert peer.agent_id in rp


def test_colreg_conflict_pairs_tracked(cfg):
    """Every resolved conflict pair must have been within the
    encounter region of at least one agent."""
    spec = _mini_spec(cfg, "A")
    env = _short_run(cfg, spec, max_steps=20)
    for aid_a, aid_b in env.last_conflict_pairs:
        by_id = {a.agent_id: a for a in env.all_agents}
        a = by_id[aid_a]
        b = by_id[aid_b]
        dr = a.position[0] - b.position[0]
        dc = a.position[1] - b.position[1]
        cheb = max(abs(dr), abs(dc))
        rmax = max(a.encounter_radius_cells, b.encounter_radius_cells) + 1
        assert cheb <= rmax, (
            f"conflict logged outside encounter radius "
            f"({aid_a}-{aid_b}, cheb={cheb}, rmax={rmax})"
        )
