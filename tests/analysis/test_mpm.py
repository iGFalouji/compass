"""Unit tests for MPM builder and _from_mpm metric functions.

All tests that do NOT need the real aggregated data use synthetic
DataFrames built from the same schema as the real MPM.

Tests that require the real data are marked with
``@pytest.mark.integration`` and skipped automatically when
``COMPASS_AGGREGATED_DIR`` is not set.
"""

from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import pytest

# ── Paths ─────────────────────────────────────────────────────────────────────
_AGG_DIR = os.environ.get(
    "COMPASS_AGGREGATED_DIR",
    "/datahome/tyavuz/compass_assets/assets/aggregated",
)
_HAS_REAL_DATA = os.path.isdir(_AGG_DIR)

# ── Imports under test ────────────────────────────────────────────────────────
from metrics.m1_nsr import (
    m1_nsr_from_mpm,
    m1_dir_changes_mean_from_mpm,
    m1_encounters_mean_from_mpm,
    m1_encounters_total_from_mpm,
)
from metrics.m2_pe import m2_pe_from_mpm, m2_pe_mean_from_mpm, m2_pe_mean_all_from_mpm
from metrics.m17_pl import m17_pl_from_mpm, m17_pl_per_agent_from_mpm
from analysis.offline.mpm_metrics import compute_all_from_mpm


# ── Synthetic MPM fixture ─────────────────────────────────────────────────────

def _make_mpm(
    n_agents: int = 4,
    statuses: list[str] | None = None,
    termination_steps: list[int] | None = None,
    starts: list[tuple[int, int]] | None = None,
    goals: list[tuple[int, int]] | None = None,
    n_reversals: list[int] | None = None,
    n_encounters: list[int] | None = None,
    pl_times: list[float] | None = None,
    tag: str = "test_tag",
    architecture: str = "decentralised",
    total_steps: int = 20,     # episode duration; AL_all uses this
) -> pd.DataFrame:
    """Build a minimal synthetic MPM DataFrame for one episode."""
    statuses = statuses or ["success", "success", "stuck", "crash"]
    termination_steps = termination_steps or [10, 8, 15, 5]
    # Chebyshev OL: start=(0,0)→goal=(5,5) → OL=5; start=(0,0)→goal=(3,6) → OL=6
    starts   = starts   or [(0, 0), (0, 0), (0, 0), (0, 0)]
    goals    = goals    or [(5, 5), (4, 4), (3, 6), (2, 8)]
    n_reversals = n_reversals or [1, 2, 3, 0]
    n_encounters = n_encounters or [2, 4, 1, 0]
    pl_times = pl_times or [0.01, 0.02, 0.0, 0.0]

    rows = []
    for i in range(n_agents):
        nav_success = int(statuses[i] == "success")
        nav_stuck   = int(statuses[i] == "stuck")
        nav_crash   = int(statuses[i] == "crash")
        ts  = termination_steps[i]
        sr, sc = starts[i]
        gr, gc = goals[i]
        ol = float(max(abs(gr - sr), abs(gc - sc)))      # Chebyshev
        al = float(ts) if nav_success else float("nan")  # NaN if not success
        pe = ol / al if not math.isnan(al) and al > 0 else float("nan")

        rows.append({
            "tag": tag,
            "experiment": "E1",
            "scenario": "S1",
            "seed": 42,
            "seed_index": 0,
            "regime": "A",
            "aggregation": "SELF",
            "fleet_size": n_agents,
            "sigma": 0.0,
            "ttl_payload": 1,
            "architecture": architecture,
            "total_steps": total_steps,
            "agent_id": i,
            "archetype_id": "A1",
            "sigma_i": 0.0,
            "comms": True,
            "start_row": sr, "start_col": sc,
            "goal_row": gr,  "goal_col": gc,
            "nav_success": nav_success,
            "nav_stuck":   nav_stuck,
            "nav_crash":   nav_crash,
            "termination_step": ts,
            "OL": ol,
            "AL": al,
            "AL_all": float(total_steps),
            "PE": pe,
            "PE_all": ol / total_steps if total_steps > 0 else float("nan"),
            "n_reversals": n_reversals[i],
            "n_encounters": n_encounters[i],
            "PL_step_time_total_s": pl_times[i],
        })
    return pd.DataFrame(rows)


# ── Tests: OL / AL / PE computation ──────────────────────────────────────────

class TestMpmFeatureComputation:
    """Validate MPM column values on the synthetic fixture."""

    def test_ol_chebyshev(self):
        """OL = max(|Δrow|, |Δcol|) — Chebyshev distance."""
        mpm = _make_mpm(
            n_agents=3,
            statuses=["success", "success", "success"],
            starts=[(0, 0), (0, 0), (2, 3)],
            goals= [(3, 5), (5, 3), (2, 3)],
            termination_steps=[6, 6, 1],
        )
        assert mpm.loc[0, "OL"] == 5.0   # max(3,5)
        assert mpm.loc[1, "OL"] == 5.0   # max(5,3)
        assert mpm.loc[2, "OL"] == 0.0   # start == goal

    def test_al_success_only(self):
        """AL = termination_step for success; NaN for stuck/crash."""
        mpm = _make_mpm()
        # agents 0,1 success; agent 2 stuck; agent 3 crash
        assert mpm.loc[0, "AL"] == 10.0
        assert mpm.loc[1, "AL"] == 8.0
        assert math.isnan(mpm.loc[2, "AL"])
        assert math.isnan(mpm.loc[3, "AL"])

    def test_pe_ratio(self):
        """PE = OL / AL for success agents."""
        mpm = _make_mpm(
            n_agents=1,
            statuses=["success"],
            starts=[(0, 0)],
            goals=[(3, 3)],
            termination_steps=[6],
        )
        expected_ol = 3.0
        expected_al = 6.0
        assert mpm.loc[0, "OL"] == pytest.approx(expected_ol)
        assert mpm.loc[0, "AL"] == pytest.approx(expected_al)
        assert mpm.loc[0, "PE"] == pytest.approx(expected_ol / expected_al)

    def test_pe_nan_for_non_success(self):
        mpm = _make_mpm(n_agents=2, statuses=["stuck", "crash"])
        assert math.isnan(mpm.loc[0, "PE"])
        assert math.isnan(mpm.loc[1, "PE"])

    def test_nav_onehot_mutually_exclusive(self):
        """nav_success + nav_stuck + nav_crash == 1 for every agent."""
        mpm = _make_mpm()
        total = mpm["nav_success"] + mpm["nav_stuck"] + mpm["nav_crash"]
        assert (total == 1).all()


# ── Tests: M1 _from_mpm ───────────────────────────────────────────────────────

class TestM1FromMpm:
    def test_nsr_basic(self):
        mpm = _make_mpm()  # 2 success, 1 stuck, 1 crash → NSR = 0.5
        assert m1_nsr_from_mpm(mpm) == pytest.approx(0.5)

    def test_nsr_all_success(self):
        mpm = _make_mpm(n_agents=3, statuses=["success"] * 3)
        assert m1_nsr_from_mpm(mpm) == pytest.approx(1.0)

    def test_nsr_all_fail(self):
        mpm = _make_mpm(n_agents=2, statuses=["crash", "stuck"])
        assert m1_nsr_from_mpm(mpm) == pytest.approx(0.0)

    def test_nsr_empty(self):
        assert m1_nsr_from_mpm(pd.DataFrame()) == 0.0

    def test_dir_changes_mean(self):
        mpm = _make_mpm(n_reversals=[0, 4, 2, 2])
        assert m1_dir_changes_mean_from_mpm(mpm) == pytest.approx(2.0)

    def test_encounters_mean(self):
        mpm = _make_mpm(n_encounters=[2, 4, 2, 0])
        assert m1_encounters_mean_from_mpm(mpm) == pytest.approx(2.0)

    def test_encounters_total(self):
        """Total unique encounters = sum(n_encounters) // 2."""
        mpm = _make_mpm(n_encounters=[4, 4, 0, 0])
        # sum = 8, unique = 4
        assert m1_encounters_total_from_mpm(mpm) == 4

    def test_encounters_total_odd_rounds_down(self):
        mpm = _make_mpm(n_encounters=[3, 2, 0, 0])
        # sum = 5, 5//2 = 2
        assert m1_encounters_total_from_mpm(mpm) == 2


# ── Tests: M2 _from_mpm ───────────────────────────────────────────────────────

class TestM2FromMpm:
    def test_pe_per_agent(self):
        mpm = _make_mpm(
            n_agents=2,
            statuses=["success", "stuck"],
            starts=[(0, 0), (0, 0)],
            goals= [(3, 3), (5, 5)],
            termination_steps=[3, 10],
        )
        pe = m2_pe_from_mpm(mpm)
        # agent 0: OL=3, AL=3 → PE=1.0
        assert pe[0] == pytest.approx(1.0)
        # agent 1: stuck → NaN
        assert math.isnan(pe[1])

    def test_pe_mean_ignores_non_success(self):
        mpm = _make_mpm(
            n_agents=2,
            statuses=["success", "crash"],
            starts=[(0, 0), (0, 0)],
            goals= [(4, 3), (5, 5)],  # OL=4 and OL=5
            termination_steps=[8, 5],
        )
        # Only agent 0 is success: PE = 4/8 = 0.5
        assert m2_pe_mean_from_mpm(mpm) == pytest.approx(0.5)

    def test_pe_mean_all_fail(self):
        mpm = _make_mpm(n_agents=2, statuses=["stuck", "crash"])
        assert math.isnan(m2_pe_mean_from_mpm(mpm))


# ── Tests: M17 _from_mpm ─────────────────────────────────────────────────────

class TestM17FromMpm:
    def test_pl_dec_sum(self):
        mpm = _make_mpm(pl_times=[0.01, 0.02, 0.03, 0.04])
        pl = m17_pl_from_mpm(mpm)
        assert pl["PL_dec_s"] == pytest.approx(0.10, abs=1e-6)
        assert math.isnan(pl["PL_CBS_s"])
        assert math.isnan(pl["PLR"])

    def test_pl_dec_cbs_episode_is_zero(self):
        """CBS episodes have planner_step_time_s=0 for all agents."""
        mpm = _make_mpm(pl_times=[0.0, 0.0, 0.0, 0.0], architecture="cbs")
        pl = m17_pl_from_mpm(mpm)
        assert pl["PL_dec_s"] == pytest.approx(0.0)

    def test_pl_per_agent(self):
        mpm = _make_mpm(n_agents=3, statuses=["s", "s", "s"],
                        pl_times=[0.1, 0.2, 0.3])
        series = m17_pl_per_agent_from_mpm(mpm)
        assert series[0] == pytest.approx(0.1)
        assert series[1] == pytest.approx(0.2)
        assert series[2] == pytest.approx(0.3)


# ── Tests: compute_all_from_mpm ───────────────────────────────────────────────

class TestComputeAllFromMpm:
    def test_output_shape(self):
        """One row per tag in output."""
        mpm1 = _make_mpm(tag="tag_A")
        mpm2 = _make_mpm(tag="tag_B")
        combined = pd.concat([mpm1, mpm2], ignore_index=True)
        result = compute_all_from_mpm(combined)
        assert len(result) == 2
        assert set(result["tag"]) == {"tag_A", "tag_B"}

    def test_expected_columns_present(self):
        mpm = _make_mpm()
        result = compute_all_from_mpm(mpm)
        for col in ["M1_NSR_mpm", "M2_PE_mean_mpm", "M16_RR_mpm",
                    "crash_rate_mpm", "stuck_rate_mpm"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_nsr_consistent_with_m1(self):
        mpm = _make_mpm()  # 2 success / 4 agents = 0.5
        result = compute_all_from_mpm(mpm)
        assert result.iloc[0]["M1_NSR_mpm"] == pytest.approx(0.5)

    def test_crash_and_stuck_rates_sum_to_complement(self):
        mpm = _make_mpm()  # 2 success, 1 stuck, 1 crash
        result = compute_all_from_mpm(mpm)
        row = result.iloc[0]
        assert row["crash_rate_mpm"] == pytest.approx(0.25)
        assert row["stuck_rate_mpm"] == pytest.approx(0.25)
        assert row["M1_NSR_mpm"] + row["crash_rate_mpm"] + row["stuck_rate_mpm"] == pytest.approx(1.0)


# ── Integration tests against real aggregated data ────────────────────────────

@pytest.mark.skipif(not _HAS_REAL_DATA, reason="Real aggregated data not available")
class TestMpmBuilderIntegration:
    """Validate MPM builder output against known episodes.parquet values."""

    @pytest.fixture(scope="class")
    def mpm(self):
        """Build MPM for E2 only (smallest experiment) without steps/tensors."""
        from pathlib import Path
        from analysis.offline.mpm import build_mpm

        return build_mpm(
            _AGG_DIR,
            load_steps=False,
            load_tensors=False,
            experiments=["E2"],
        )

    @pytest.fixture(scope="class")
    def episodes_e2(self):
        import pandas as pd
        return pd.read_parquet(
            f"{_AGG_DIR}/episodes.parquet",
            filters=[("experiment", "==", "E2")],
        )

    def test_row_count(self, mpm, episodes_e2):
        """Total MPM rows = sum of fleet_size across episodes."""
        expected = int(episodes_e2["n_agents"].sum())
        assert len(mpm) == expected

    def test_nav_onehot(self, mpm):
        """nav_success + nav_stuck + nav_crash == 1 for every row."""
        total = mpm["nav_success"] + mpm["nav_stuck"] + mpm["nav_crash"]
        assert (total == 1).all()

    def test_ol_non_negative(self, mpm):
        assert (mpm["OL"] >= 0).all()

    def test_al_nan_for_non_success(self, mpm):
        non_success = mpm[mpm["nav_success"] == 0]
        assert non_success["AL"].isna().all()

    def test_al_positive_for_success(self, mpm):
        success = mpm[mpm["nav_success"] == 1]
        assert (success["AL"] > 0).all()

    def test_pe_bounded(self, mpm):
        """PE = OL/AL ≤ 1.0 + tolerance (optimal agent takes exactly OL steps)."""
        pe_valid = mpm["PE"].dropna()
        # PE > 1 means agent took fewer steps than Chebyshev optimal — impossible
        assert (pe_valid <= 1.0 + 1e-4).all(), \
            f"PE > 1 found: {pe_valid[pe_valid > 1.0 + 1e-4]}"

    def test_nsr_matches_episodes(self, mpm, episodes_e2):
        """M1_NSR from MPM must match episodes.parquet M1_NSR for each tag."""
        from metrics.m1_nsr import m1_nsr_from_mpm
        errors = []
        for tag, grp in mpm.groupby("tag"):
            nsr_mpm = m1_nsr_from_mpm(grp)
            nsr_ep  = float(episodes_e2.loc[episodes_e2["tag"] == tag, "M1_NSR"].iloc[0])
            if abs(nsr_mpm - nsr_ep) > 1e-4:
                errors.append(f"tag={tag}: mpm={nsr_mpm:.4f} ep={nsr_ep:.4f}")
        assert not errors, "\n".join(errors[:5])

    def test_pe_mean_close_to_episodes(self, mpm, episodes_e2):
        """M2_PE_mean_all (all-agent PE) must closely match episodes.parquet M2_PE_mean.

        Note: the online metric computes PE for every agent (including
        stuck/crash) using their partial path length.  ``PE_all = OL /
        termination_step`` replicates that.  ``PE`` (success-only) is
        semantically different and will not match.  Allow 2% relative error.
        """
        errors = []
        for tag, grp in mpm.groupby("tag"):
            pe_mpm = m2_pe_mean_all_from_mpm(grp)
            row    = episodes_e2[episodes_e2["tag"] == tag]
            if row.empty:
                continue
            pe_ep = float(row["M2_PE_mean"].iloc[0])
            if math.isnan(pe_ep) or math.isnan(pe_mpm):
                continue
            rel_err = abs(pe_mpm - pe_ep) / (pe_ep + 1e-9)
            if rel_err > 0.02:
                errors.append(f"tag={tag}: mpm={pe_mpm:.4f} ep={pe_ep:.4f} err={rel_err:.2%}")
        assert not errors, f"{len(errors)} tags with >2% PE_all error:\n" + "\n".join(errors[:5])

    def test_n_encounters_non_negative(self, mpm):
        assert (mpm["n_encounters"] >= 0).all()
