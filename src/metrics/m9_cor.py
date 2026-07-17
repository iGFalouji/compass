"""M9 — Communication Overhead Ratio (§7.4)."""

from __future__ import annotations


def m9_comm_overhead(result) -> float:
    denom = result.n_agents * result.total_steps
    return result.total_messages / denom if denom > 0 else 0.0
