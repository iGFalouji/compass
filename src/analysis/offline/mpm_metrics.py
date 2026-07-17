"""MPM post-hoc metric computation.

Given the MPM DataFrame (one row per agent per episode), compute
episode-level metrics by grouping on ``tag``.

Metrics computable from MPM
---------------------------
  M1_NSR_mpm         Navigation Success Rate
  M1_dir_changes     Mean direction changes per agent
  M1_encounters_mean Mean encounters per agent
  M1_encounters_total Unique encounter events (sum / 2)
  M2_PE_mean_mpm     Path Efficiency (mean over successful agents)
  M16_RR_mpm         Reversal Rate (total reversals / total steps)
  M17_PL_dec_mpm     Total decentralised planning time (from steps)
  crash_rate_mpm     Fraction of agents that crashed
  stuck_rate_mpm     Fraction of agents that got stuck

Metrics NOT computable from MPM
--------------------------------
  M4_CCR, M5_BMA     — need full belief maps + GT grid (tensor stage)
  M7_ENT, M8_CV      — need belief tensor
  M9_COR             — fleet-level message counter only
  M10_NR             — batch OLS metric (across sigma levels)
  M11–M16            — per-step fleet-level data
  D1_TA              — needs trust_mean_others split by outcome (trust stage)
"""

from __future__ import annotations

import pandas as pd

from metrics.m1_nsr import (
    m1_nsr_from_mpm,
    m1_dir_changes_mean_from_mpm,
    m1_encounters_mean_from_mpm,
    m1_encounters_total_from_mpm,
)
from metrics.m2_pe import m2_pe_mean_from_mpm
from metrics.m17_pl import m17_pl_from_mpm


def compute_all_from_mpm(mpm: pd.DataFrame) -> pd.DataFrame:
    """Compute all MPM-computable episode metrics and return one row per episode.

    Parameters
    ----------
    mpm:
        MPM DataFrame (one row per agent per episode).

    Returns
    -------
    pd.DataFrame
        One row per episode (one ``tag``).  Columns include all identity
        columns plus the computed metrics.
    """
    identity = [
        "tag", "experiment", "scenario", "seed", "seed_index",
        "regime", "aggregation", "fleet_size", "sigma",
        "ttl_payload", "architecture",
    ]
    identity_present = [c for c in identity if c in mpm.columns]

    records: list[dict] = []
    for tag, grp in mpm.groupby("tag"):
        # Identity (same for all rows in group)
        row: dict = {c: grp[c].iloc[0] for c in identity_present}

        row["M1_NSR_mpm"]          = m1_nsr_from_mpm(grp)
        row["M1_dir_changes_mean"] = m1_dir_changes_mean_from_mpm(grp)
        row["M1_enc_mean"]         = m1_encounters_mean_from_mpm(grp)
        row["M1_enc_total"]        = m1_encounters_total_from_mpm(grp)
        row["M2_PE_mean_mpm"]      = m2_pe_mean_from_mpm(grp)
        row["crash_rate_mpm"]      = float(grp["nav_crash"].mean())
        row["stuck_rate_mpm"]      = float(grp["nav_stuck"].mean())

        # M16 reversal rate: total_reversals / total_steps
        # total_steps = sum(termination_step) across all agents
        total_rev   = int(grp["n_reversals"].sum())
        total_steps = int(grp["termination_step"].sum())
        row["M16_RR_mpm"] = total_rev / total_steps if total_steps > 0 else float("nan")

        # M17 planning latency
        pl = m17_pl_from_mpm(grp)
        row["M17_PL_dec_mpm"] = pl["PL_dec_s"]

        records.append(row)

    return pd.DataFrame(records)
