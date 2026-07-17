"""M10 — Noise Resilience (NR, §7.3).

Normalised degradation slope of NSR/PE with increasing sigma, derived
from the noisy-oracle batch (§5.2):

    NR_X = -d(X)/d(sigma),   X ∈ {NSR, PE}

This is a **batch-level** metric — it requires multiple episodes at
different sigma values and is computed in offline analysis
(see src/analysis/stats.py).  At the single-episode level this module
returns ``nan``; the aggregator stores it as such so that downstream
analysis pipelines can group episodes by sigma and compute NR
post-hoc.

The previous per-episode ``network_reach`` proxy has been moved to the
diagnostics module (D5_NR_proxy) to avoid confusion with the paper
definition.
"""

from __future__ import annotations


def m10_nr(result) -> float:  # noqa: ARG001
    """Per-episode NR is undefined; returns nan.  Computed in analysis."""
    return float("nan")
