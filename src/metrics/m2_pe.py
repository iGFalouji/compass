"""M2 — Path Efficiency (§7.1).

Distance metric: **Chebyshev** — ``max(|Δrow|, |Δcol|)``
This is the theoretically correct optimal path length for 8-directional grid
movement (N/S/E/W/NE/NW/SE/SW).  Origin (0,0) = top-left.

Online functions (simulator):
    m2_path_efficiency(result) -> dict[int, float]

Offline / MPM functions:
    m2_pe_from_mpm(episode_mpm)      -> dict[int, float]   per-agent PE
    m2_pe_mean_from_mpm(episode_mpm) -> float               episode mean PE
"""

from __future__ import annotations

import pandas as pd


# ── Online (simulator) ────────────────────────────────────────────────────────

def m2_path_efficiency(result) -> dict[int, float]:
    """PE_i = L*_i / L_actual_i.  Returns per-agent dict (1.0 = optimal).

    L* = Chebyshev distance from start to goal.
    L_actual = number of steps in the recorded path (includes stays).
    """
    pe: dict[int, float] = {}
    for aid in result.paths:
        l_actual = len(result.paths[aid]) - 1
        if l_actual <= 0:
            pe[aid] = 1.0
            continue
        sr, sc = result.starts[aid]
        gr, gc = result.goals[aid]
        l_star = max(abs(sr - gr), abs(sc - gc))   # Chebyshev
        pe[aid] = l_star / l_actual if l_actual > 0 else 1.0
    return pe


# ── Offline / MPM ─────────────────────────────────────────────────────────────

def m2_pe_from_mpm(episode_mpm: pd.DataFrame) -> dict[int, float]:
    """Per-agent PE from the MPM ``OL`` and ``AL`` columns.

    Parameters
    ----------
    episode_mpm:
        MPM rows for a single episode.  Must contain columns
        ``agent_id``, ``OL`` (Chebyshev optimal length),
        ``AL`` (actual steps, NaN for stuck/crash), ``PE`` (OL/AL).
    """
    if episode_mpm.empty:
        return {}
    return {
        int(row["agent_id"]): float(row["PE"])
        for _, row in episode_mpm.iterrows()
    }


def m2_pe_mean_from_mpm(episode_mpm: pd.DataFrame) -> float:
    """Mean PE over successful agents only (``PE`` column, NaN for non-success)."""
    if episode_mpm.empty or "PE" not in episode_mpm.columns:
        return float("nan")
    valid = episode_mpm["PE"].dropna()
    return float(valid.mean()) if not valid.empty else float("nan")


def m2_pe_mean_all_from_mpm(episode_mpm: pd.DataFrame) -> float:
    """Mean PE over ALL agents using ``PE_all`` column (matches episodes.parquet M2_PE_mean).

    ``PE_all = OL / termination_step`` regardless of final status.  This
    replicates the online metric which computes PE for every agent in
    ``result.paths``, including crashed/stuck agents.
    """
    if episode_mpm.empty or "PE_all" not in episode_mpm.columns:
        return float("nan")
    valid = episode_mpm["PE_all"].dropna()
    return float(valid.mean()) if not valid.empty else float("nan")
