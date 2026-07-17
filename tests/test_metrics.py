"""Unit tests for src/metrics/ (ACSOS 2026 §7).

One test per metric (or per meaningful edge-case).
All tests use a lightweight ``SimpleNamespace`` fixture — no simulator run.

Fixture layout
--------------
* ``_make_result()`` — base factory for a 2-agent, 4×4 episode result.
  Individual tests mutate only the fields they need.
* ``GRID_4x4`` — 4×4 obstacle mask; cells (1,1) and (2,2) are obstacles
  (``CELL_OBSTACLE = 1``), all others free (14 free cells total).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

# ── Metric imports (canonical paths under src/metrics/) ──────────────────────
from metrics.m1_nsr import m1_nsr
from metrics.m2_pe import m2_path_efficiency
from metrics.m3_esr import m3_encounter_safety
from metrics.m4_ccr import m4_ccr
from metrics.m5_bma import m5_belief_map_accuracy
from metrics.m6_bmc import m6_belief_map_coverage
from metrics.m7_entropy import m7_entropy
from metrics.m8_cv import m8_consensus_variation
from metrics.m9_cor import m9_comm_overhead
from metrics.m10_nr import m10_nr
from metrics.m13_spl import m13_spl
from metrics.m16_rr import m16_reversal_rate
from metrics.m17_pl import m17_planning_latency
from metrics.m18_ipd import m18_ipd
from metrics.diagnostics import d1_trust_accuracy, d5_network_reach
from metrics.aggregator import compute_all_metrics

# CELL_OBSTACLE = 1  (env/grid.py)
_OBS = 1
_FREE = 0

# ── Shared 4×4 grid ───────────────────────────────────────────────────────────
# Layout (row, col):
#   (1,1) = obstacle, (2,2) = obstacle → 14 free cells
GRID_4x4 = np.zeros((4, 4), dtype=np.int8)
GRID_4x4[1, 1] = _OBS
GRID_4x4[2, 2] = _OBS


def _spec(**overrides):
    base = dict(
        architecture="decentralised",
        experiment="E1",
        regime="A",
        scenario="S1",
        aggregation="SELF",
        ttl_payload=1,
        fleet_size=2,
        sigma=0.0,
        seed_index=0,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _make_result(**overrides):
    """Return a minimal 2-agent EpisodeResult-like namespace.

    Agent 0: starts (0,0) → goal (3,3).  Path takes a detour (5 steps).
    Agent 1: starts (0,3) → goal (3,0).  Crashes after 2 steps.
    """
    base = dict(
        n_agents=2,
        statuses={0: "success", 1: "crash"},
        # Agent 0: (0,0)→(1,0)→(2,0)→(3,0)→(3,1)→(3,2)→(3,3)  (6 waypoints = 5 steps)
        # Agent 1: (0,3)→(1,3)→(2,3)                             (3 waypoints = 2 steps)
        paths={
            0: [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)],
            1: [(0, 3), (1, 3), (2, 3)],
        },
        starts={0: (0, 0), 1: (0, 3)},
        goals={0: (3, 3), 1: (3, 0)},
        grid_obstacle_mask=GRID_4x4.copy(),
        # Belief maps: only agent 0 explored some cells
        belief_maps_final={
            0: {(1, 1): 0.9, (0, 0): 0.05},   # (1,1) is obstacle  → TP
            1: {},
        },
        trust_maps_final={
            0: {0: 1.0, 1: 0.3},   # agent 0 has low trust in agent 1
            1: {0: 0.7, 1: 1.0},
        },
        reputation_maps_final={
            0: {0: 1.0, 1: 0.3},
            1: {0: 0.7, 1: 1.0},
        },
        total_messages=10,
        total_steps=6,
        n_reversals={0: 1, 1: 0},
        termination_steps={0: 6, 1: 2},
        pl_dec_s=0.05,
        pl_cbs_s=None,
        cbs_infeasible=False,
        spec=_spec(),
    )
    base.update(overrides)
    return SimpleNamespace(**base)


# ─────────────────────────────────────────────────────────────────────────────
# M1 — Navigation Success Rate
# ─────────────────────────────────────────────────────────────────────────────

def test_m1_nsr_all_success():
    r = _make_result(n_agents=2, statuses={0: "success", 1: "success"})
    assert m1_nsr(r) == 1.0


def test_m1_nsr_all_crash():
    r = _make_result(n_agents=2, statuses={0: "crash", 1: "crash"})
    assert m1_nsr(r) == 0.0


def test_m1_nsr_partial():
    r = _make_result(n_agents=2, statuses={0: "success", 1: "crash"})
    assert m1_nsr(r) == pytest.approx(0.5)


def test_m1_nsr_empty_fleet():
    r = _make_result(n_agents=0, statuses={})
    assert m1_nsr(r) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# M2 — Path Efficiency
# ─────────────────────────────────────────────────────────────────────────────

def test_m2_pe_optimal_path():
    """Chebyshev L* = max(|3-0|,|3-0|) = 3. Path has 3 steps → PE = 1.0."""
    r = _make_result(
        paths={0: [(0, 0), (1, 1), (2, 2), (3, 3)]},
        starts={0: (0, 0)},
        goals={0: (3, 3)},
    )
    pe = m2_path_efficiency(r)
    assert pe[0] == pytest.approx(1.0)


def test_m2_pe_detour():
    """L*=3 but 5 steps taken → PE = 3/5 = 0.6."""
    r = _make_result(
        paths={0: [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 3)]},
        starts={0: (0, 0)},
        goals={0: (3, 3)},
    )
    pe = m2_path_efficiency(r)
    assert pe[0] == pytest.approx(3 / 5)


def test_m2_pe_start_equals_goal():
    """Start == goal → L* = 0, path length = 0 → PE = 1.0 (trivial case)."""
    r = _make_result(
        paths={0: [(1, 0)]},
        starts={0: (1, 0)},
        goals={0: (1, 0)},
    )
    pe = m2_path_efficiency(r)
    assert pe[0] == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# M4 — Collective Coverage Ratio
# ─────────────────────────────────────────────────────────────────────────────

def test_m4_ccr_no_coverage():
    """No belief-map entries → 0 free cells covered → CCR = 0."""
    r = _make_result(belief_maps_final={0: {}, 1: {}})
    assert m4_ccr(r) == pytest.approx(0.0)


def test_m4_ccr_partial_coverage():
    """Agent 0 covers 3 free cells out of 14 total → CCR ≈ 3/14."""
    free_cells = {(0, 0): 0.1, (0, 1): 0.1, (0, 2): 0.1}
    r = _make_result(belief_maps_final={0: free_cells, 1: {}})
    assert m4_ccr(r) == pytest.approx(3 / 14, rel=1e-3)


def test_m4_ccr_obstacle_keys_excluded():
    """Belief keys on obstacle cells do NOT count toward union_free."""
    r = _make_result(
        belief_maps_final={
            0: {(1, 1): 0.9},   # (1,1) is obstacle → excluded
            1: {},
        }
    )
    assert m4_ccr(r) == pytest.approx(0.0)


def test_m4_ccr_union_across_agents():
    """Union de-duplicates cells seen by multiple agents."""
    r = _make_result(
        belief_maps_final={
            0: {(0, 0): 0.1, (0, 1): 0.1},
            1: {(0, 1): 0.2, (0, 2): 0.2},   # (0,1) shared
        }
    )
    # unique free cells: (0,0), (0,1), (0,2) = 3 out of 14
    assert m4_ccr(r) == pytest.approx(3 / 14, rel=1e-3)


def test_m4_ccr_none_mask():
    r = _make_result(grid_obstacle_mask=None)
    assert math.isnan(m4_ccr(r))


# ─────────────────────────────────────────────────────────────────────────────
# M5 — Belief-Map Accuracy (F1)
# ─────────────────────────────────────────────────────────────────────────────

def test_m5_bma_perfect():
    """Agent believes exactly the obstacle cells → F1 = 1.0."""
    # (1,1) is obstacle; agent says P(obstacle|(1,1)) = 0.9 (>0.5 = TP)
    r = _make_result(
        belief_maps_final={0: {(1, 1): 0.9}, 1: {(2, 2): 0.9}},
    )
    bma = m5_belief_map_accuracy(r)
    assert bma[0] == pytest.approx(1.0)
    assert bma[1] == pytest.approx(1.0)


def test_m5_bma_empty_belief():
    r = _make_result(belief_maps_final={0: {}, 1: {}})
    bma = m5_belief_map_accuracy(r)
    # no predictions → F1 = 0
    assert bma[0] == pytest.approx(0.0)


def test_m5_bma_all_false_positives():
    """Agent thinks free cells are obstacles → precision=0 → F1=0."""
    r = _make_result(
        belief_maps_final={
            0: {(0, 0): 0.9, (0, 1): 0.9},  # free cells, wrong prediction
            1: {},
        }
    )
    bma = m5_belief_map_accuracy(r)
    assert bma[0] == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# M9 — Communication Overhead Ratio
# ─────────────────────────────────────────────────────────────────────────────

def test_m9_cor_formula():
    """COR = total_messages / (n_agents × total_steps)."""
    r = _make_result(total_messages=10, n_agents=2, total_steps=5)
    assert m9_comm_overhead(r) == pytest.approx(10 / (2 * 5))


def test_m9_cor_zero_messages():
    r = _make_result(total_messages=0, n_agents=2, total_steps=5)
    assert m9_comm_overhead(r) == pytest.approx(0.0)


def test_m9_cor_zero_denom():
    r = _make_result(total_messages=5, n_agents=0, total_steps=0)
    assert m9_comm_overhead(r) == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# M10 — Noise Resilience (batch-only → nan per episode)
# ─────────────────────────────────────────────────────────────────────────────

def test_m10_nr_always_nan():
    """M10 NR is a batch metric; per-episode result must be nan."""
    r = _make_result()
    assert math.isnan(m10_nr(r))


# ─────────────────────────────────────────────────────────────────────────────
# M13 — Success-weighted Path Length
# ─────────────────────────────────────────────────────────────────────────────

def test_m13_spl_all_optimal():
    """S=1 and L=L* for both agents → SPL = 1.0."""
    r = _make_result(
        n_agents=2,
        statuses={0: "success", 1: "success"},
        paths={
            0: [(0, 0), (1, 1), (2, 2), (3, 3)],  # 3 steps, L*=3
            1: [(0, 3), (1, 2), (2, 1), (3, 0)],  # 3 steps, L*=3
        },
        starts={0: (0, 0), 1: (0, 3)},
        goals={0: (3, 3), 1: (3, 0)},
    )
    assert m13_spl(r) == pytest.approx(1.0)


def test_m13_spl_failed_agent():
    """A crashed agent contributes 0 to SPL."""
    r = _make_result(
        n_agents=2,
        statuses={0: "success", 1: "crash"},
        paths={
            0: [(0, 0), (1, 1), (2, 2), (3, 3)],  # 3 steps, L*=3 → 1.0
            1: [(0, 3), (1, 3)],                   # crashed → 0
        },
        starts={0: (0, 0), 1: (0, 3)},
        goals={0: (3, 3), 1: (3, 0)},
    )
    # SPL = (1.0 + 0.0) / 2 = 0.5
    assert m13_spl(r) == pytest.approx(0.5)


# ─────────────────────────────────────────────────────────────────────────────
# M16 — Reversal Rate
# ─────────────────────────────────────────────────────────────────────────────

def test_m16_rr_no_reversals():
    r = _make_result(n_reversals={0: 0, 1: 0})
    assert m16_reversal_rate(r) == pytest.approx(0.0)


def test_m16_rr_formula():
    """total_reversals = 2; total_steps = (6 + 2) = 8 → RR = 2/8 = 0.25."""
    r = _make_result(n_reversals={0: 2, 1: 0})
    # paths are 7 and 3 waypoints → 6+2=8 steps
    assert m16_reversal_rate(r) == pytest.approx(2 / 8)


# ─────────────────────────────────────────────────────────────────────────────
# M17 — Planning Latency
# ─────────────────────────────────────────────────────────────────────────────

def test_m17_pl_dec_only():
    """No CBS run → PL_CBS_s = nan, PLR = nan."""
    r = _make_result(pl_dec_s=0.05, pl_cbs_s=None, cbs_infeasible=False)
    out = m17_planning_latency(r)
    assert out["PL_dec_s"] == pytest.approx(0.05)
    assert math.isnan(out["PL_CBS_s"])
    assert math.isnan(out["PLR"])


def test_m17_pl_with_cbs():
    """CBS ran successfully → PLR = PL_CBS_s / PL_dec_s."""
    r = _make_result(pl_dec_s=0.10, pl_cbs_s=0.50, cbs_infeasible=False)
    out = m17_planning_latency(r)
    assert out["PL_dec_s"] == pytest.approx(0.10)
    assert out["PL_CBS_s"] == pytest.approx(0.50)
    assert out["PLR"] == pytest.approx(5.0)


def test_m17_pl_cbs_infeasible():
    """Infeasible CBS → PLR = nan regardless of timing."""
    r = _make_result(pl_dec_s=0.10, pl_cbs_s=0.50, cbs_infeasible=True)
    out = m17_planning_latency(r)
    assert math.isnan(out["PLR"])


def test_m17_pl_cbs_timeout():
    """Timeout sentinel → PLR = nan."""
    sentinel = 300.0
    r = _make_result(pl_dec_s=0.10, pl_cbs_s=sentinel, cbs_infeasible=False)
    out = m17_planning_latency(r, cbs_timeout_sentinel_s=sentinel)
    assert math.isnan(out["PLR"])


# ─────────────────────────────────────────────────────────────────────────────
# M18 — Intra-fleet Path Divergence (IPD)
# ─────────────────────────────────────────────────────────────────────────────

def test_m18_ipd_identical_paths():
    """Two agents with the exact same trajectory → Fréchet = 0 → IPD = 0."""
    path = [(0, 0), (1, 0), (2, 0), (3, 0)]
    r = _make_result(paths={0: path, 1: path})
    assert m18_ipd(r) == pytest.approx(0.0, abs=1e-9)


def test_m18_ipd_divergent_paths():
    """Paths that never overlap → IPD > 0."""
    r = _make_result(
        paths={
            0: [(0, 0), (1, 0), (2, 0), (3, 0)],
            1: [(0, 3), (1, 3), (2, 3), (3, 3)],
        }
    )
    assert m18_ipd(r) > 0.0


def test_m18_ipd_single_agent_nan():
    """Fleet with only 1 agent → undefined → nan."""
    r = _make_result(paths={0: [(0, 0), (1, 1), (2, 2)]})
    assert math.isnan(m18_ipd(r))


def test_m18_ipd_short_path_excluded():
    """Agents with < 2 waypoints are skipped; if fewer than 2 remain → nan."""
    r = _make_result(paths={0: [(0, 0)], 1: [(1, 1)]})   # 1 waypoint each
    assert math.isnan(m18_ipd(r))


# ─────────────────────────────────────────────────────────────────────────────
# D1 — Trust Accuracy
# ─────────────────────────────────────────────────────────────────────────────

def test_d1_trust_accuracy_positive():
    """Successful agent has higher mean trust than crashed agent → TA > 0."""
    r = _make_result(
        statuses={0: "success", 1: "crash"},
        trust_maps_final={
            0: {0: 1.0, 1: 0.8},   # agent 0 trusts neighbours highly
            1: {0: 0.2, 1: 1.0},   # agent 1 is distrusted by itself (proxy)
        },
    )
    ta = d1_trust_accuracy(r)
    # mean trust of agent 0 towards others = 0.8; agent 1 towards others = 0.2
    assert ta == pytest.approx(0.8 - 0.2)


def test_d1_trust_accuracy_no_crash():
    """No crash agents → TA = 0.0 (cannot compute difference)."""
    r = _make_result(statuses={0: "success", 1: "success"})
    assert d1_trust_accuracy(r) == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# D5 — Network Reach proxy
# ─────────────────────────────────────────────────────────────────────────────

def test_d5_network_reach_fully_contacted():
    """Each agent has meaningfully updated trust in the other → reach = 1.0."""
    r = _make_result(
        n_agents=2,
        trust_maps_final={
            0: {0: 1.0, 1: 0.8},  # |0.8 - 0.5| = 0.3 > 0.01
            1: {0: 0.7, 1: 1.0},  # |0.7 - 0.5| = 0.2 > 0.01
        },
    )
    assert d5_network_reach(r) == pytest.approx(1.0)


def test_d5_network_reach_no_contact():
    """All non-self trust values are exactly 0.5 (uninformed) → reach = 0."""
    r = _make_result(
        n_agents=2,
        trust_maps_final={
            0: {0: 1.0, 1: 0.5},
            1: {0: 0.5, 1: 1.0},
        },
    )
    assert d5_network_reach(r) == pytest.approx(0.0)


def test_d5_network_reach_single_agent():
    r = _make_result(n_agents=1, trust_maps_final={0: {0: 1.0}})
    assert d5_network_reach(r) == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Aggregator: key completeness
# ─────────────────────────────────────────────────────────────────────────────

_EXPECTED_KEYS = {
    "M1_NSR", "M2_PE_mean", "M3_ESR", "M4_CCR",
    "M5_BMA_mean", "M6_BMC_mean", "M7_ENT_mean", "M8_CV",
    "M9_COR", "M10_NR",
    "M11_CRep", "M12_SRep", "M13_SPL", "M14_CC_mean",
    "M15_MSI", "M16_RR",
    "M17_PL_dec", "M17_PL_CBS", "M17_PLR",
    "M18_IPD",
    "crash_rate", "stuck_rate",
    "D1_TA", "D2_RCS", "D3_EBU", "D4_CUR", "D5_NR_proxy",
    # condition columns
    "architecture", "experiment", "regime", "scenario",
    "aggregation", "ttl_payload", "fleet_size", "sigma",
    "seed_index", "total_steps", "total_messages",
}


def test_aggregator_key_completeness():
    """compute_all_metrics must return all expected keys."""
    r = _make_result()
    out = compute_all_metrics(r)
    missing = _EXPECTED_KEYS - set(out.keys())
    assert not missing, f"Aggregator missing keys: {missing}"


def test_aggregator_m1_consistent():
    """Aggregator M1_NSR agrees with standalone m1_nsr call."""
    r = _make_result()
    assert compute_all_metrics(r)["M1_NSR"] == pytest.approx(m1_nsr(r))


def test_aggregator_m4_is_ccr_not_crash_rate():
    """M4_CCR must reflect coverage, not the crash rate scalar."""
    r = _make_result(
        belief_maps_final={0: {(0, 0): 0.1, (0, 1): 0.1}, 1: {}},
    )
    out = compute_all_metrics(r)
    # 2 free cells covered / 14 free cells = CCR ≈ 0.143
    assert out["M4_CCR"] == pytest.approx(2 / 14, rel=1e-3)
    # crash_rate != M4_CCR (crash_rate = 0.5 here)
    assert out["M4_CCR"] != pytest.approx(out["crash_rate"])


def test_aggregator_m10_is_nan():
    """M10_NR must be nan (batch-only metric)."""
    r = _make_result()
    assert math.isnan(compute_all_metrics(r)["M10_NR"])

