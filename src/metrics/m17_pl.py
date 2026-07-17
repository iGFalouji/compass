"""M17 — Planning Latency (§7.6).

Returns:
    dict with three scalars: ``PL_dec_s`` (total decentralised planner
    time), ``PL_CBS_s`` (total CBS time; ``nan`` when not applicable or
    the solver timed out), and ``PLR`` (ratio PL_CBS / PL_dec).

Note on CBS timing
------------------
CBS solves the full episode upfront (episode-level).  The per-step column
``planner_step_time_s`` is 0.0 for all agents in CBS episodes.  Total CBS
wall time lives in episodes.parquet ``PL_CBS_s``; it is NOT available in
the MPM per-agent representation.  ``m17_pl_from_mpm`` therefore returns
``PL_CBS_s = nan`` and ``PLR = nan`` — join with episodes.parquet to fill
these if needed.

Online functions (simulator):
    m17_planning_latency(result) -> dict

Offline / MPM functions:
    m17_pl_from_mpm(episode_mpm)          -> dict   (PL_dec_s per episode)
    m17_pl_per_agent_from_mpm(episode_mpm) -> pd.Series (per-agent totals)
"""

from __future__ import annotations

import pandas as pd


# ── Online (simulator) ────────────────────────────────────────────────────────

def m17_planning_latency(result, cbs_timeout_sentinel_s: float = 300.0) -> dict:
    pl_dec = float(result.pl_dec_s)
    pl_cbs = (
        float(result.pl_cbs_s)
        if result.pl_cbs_s is not None else float("nan")
    )
    plr = float("nan")
    if (
        result.pl_cbs_s is not None
        and pl_dec > 0
        and not result.cbs_infeasible
        and result.pl_cbs_s != cbs_timeout_sentinel_s
    ):
        plr = float(result.pl_cbs_s / pl_dec)
    return {"PL_dec_s": pl_dec, "PL_CBS_s": pl_cbs, "PLR": plr}


# ── Offline / MPM ─────────────────────────────────────────────────────────────

def m17_pl_from_mpm(episode_mpm: pd.DataFrame) -> dict:
    """Episode-level planning latency from MPM ``PL_step_time_total_s``.

    Parameters
    ----------
    episode_mpm:
        MPM rows for a single episode.  Must contain column
        ``PL_step_time_total_s`` (float32, 0.0 for CBS episodes).

    Returns
    -------
    dict with keys:
        ``PL_dec_s``  — sum of per-agent planning times (decentralised
                        planners; 0.0 for CBS episodes)
        ``PL_CBS_s``  — always NaN (episode-level CBS time is not in MPM;
                        join with episodes.parquet to fill)
        ``PLR``       — always NaN for the same reason
    """
    if episode_mpm.empty or "PL_step_time_total_s" not in episode_mpm.columns:
        return {"PL_dec_s": float("nan"), "PL_CBS_s": float("nan"), "PLR": float("nan")}
    pl_dec = float(episode_mpm["PL_step_time_total_s"].sum())
    return {"PL_dec_s": pl_dec, "PL_CBS_s": float("nan"), "PLR": float("nan")}


def m17_pl_per_agent_from_mpm(episode_mpm: pd.DataFrame) -> pd.Series:
    """Per-agent total planning time series (index = agent_id)."""
    if episode_mpm.empty or "PL_step_time_total_s" not in episode_mpm.columns:
        return pd.Series(dtype="float32")
    return episode_mpm.set_index("agent_id")["PL_step_time_total_s"]
