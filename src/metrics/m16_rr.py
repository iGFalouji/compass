"""M16 — Reversal Rate (§7.2)."""

from __future__ import annotations


def m16_reversal_rate(result) -> float:
    total_rev = sum(result.n_reversals.values())
    total_steps = sum(len(p) - 1 for p in result.paths.values())
    return total_rev / total_steps if total_steps > 0 else 0.0
