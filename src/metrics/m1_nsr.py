"""M1 — Navigation Success Rate (§7.1).

Also contains the two new per-agent navigation diagnostics:
  * direction changes  (``n_reversals`` — reuses agent_meta column)
  * encounter count    (``n_encounters`` — derived from encounters.parquet)

Online functions (simulator):
    m1_nsr(result) -> float

Offline / MPM functions (operate on MPM DataFrame):
    m1_nsr_from_mpm(episode_mpm)           -> float
    m1_dir_changes_mean_from_mpm(episode_mpm) -> float   (mean n_reversals)
    m1_encounters_mean_from_mpm(episode_mpm)  -> float   (mean n_encounters)
    m1_encounters_total_from_mpm(episode_mpm) -> int     (sum n_encounters)
"""

from __future__ import annotations

import pandas as pd

from utils.config import AgentStatus


# ── Online (simulator) ────────────────────────────────────────────────────────

def m1_nsr(result) -> float:
    """Fraction of agents that reached their goal in this episode."""
    n = result.n_agents
    successes = sum(
        1 for s in result.statuses.values() if s == AgentStatus.SUCCESS.value
    )
    return successes / n if n > 0 else 0.0


# ── Offline / MPM ─────────────────────────────────────────────────────────────

def m1_nsr_from_mpm(episode_mpm: pd.DataFrame) -> float:
    """NSR from MPM: fraction of agents with nav_success == 1.

    Parameters
    ----------
    episode_mpm:
        Rows of the MPM DataFrame for a single episode (one tag).
        Must contain column ``nav_success`` (int8, 0/1).
    """
    if episode_mpm.empty:
        return 0.0
    return float(episode_mpm["nav_success"].mean())


def m1_dir_changes_mean_from_mpm(episode_mpm: pd.DataFrame) -> float:
    """Mean number of direction changes (reversals) per agent in the episode.

    Uses the ``n_reversals`` column already present in agent_meta /MPM.
    """
    if episode_mpm.empty or "n_reversals" not in episode_mpm.columns:
        return float("nan")
    return float(episode_mpm["n_reversals"].mean())


def m1_encounters_mean_from_mpm(episode_mpm: pd.DataFrame) -> float:
    """Mean number of encounters per agent in the episode."""
    if episode_mpm.empty or "n_encounters" not in episode_mpm.columns:
        return float("nan")
    return float(episode_mpm["n_encounters"].mean())


def m1_encounters_total_from_mpm(episode_mpm: pd.DataFrame) -> int:
    """Total encounter events in the episode (sum across all agents,
    counting each encounter once per agent involved).
    """
    if episode_mpm.empty or "n_encounters" not in episode_mpm.columns:
        return 0
    # Each encounter is logged once as agent_i AND once as agent_j, so
    # summing n_encounters double-counts. Divide by 2 for unique events.
    return int(episode_mpm["n_encounters"].sum() // 2)
