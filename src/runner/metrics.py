"""Deprecated shim — metrics have moved to the ``metrics`` package.

This module is kept to avoid breaking any lingering imports of
``runner.metrics``.  All functionality now lives in ``src/metrics/``
(one ``m*.py`` file per paper metric plus ``aggregator.py``).  Update
imports to ``from metrics import compute_all_metrics``.
"""

from __future__ import annotations

from metrics import CBS_TIMEOUT_SENTINEL_S, compute_all_metrics  # noqa: F401
from metrics.m1_nsr import m1_nsr  # noqa: F401
from metrics.m2_pe import m2_path_efficiency  # noqa: F401
from metrics.m3_esr import m3_encounter_safety  # noqa: F401
from metrics.m4_ccr import m4_ccr  # noqa: F401
from metrics.m5_bma import m5_belief_map_accuracy  # noqa: F401
from metrics.m6_bmc import m6_belief_map_coverage  # noqa: F401
from metrics.m7_entropy import m7_entropy  # noqa: F401
from metrics.m8_cv import m8_consensus_variation  # noqa: F401
from metrics.m9_cor import m9_comm_overhead  # noqa: F401
from metrics.m10_nr import m10_nr  # noqa: F401
from metrics.m13_spl import m13_spl  # noqa: F401
from metrics.m14_cc import m14_connected_components  # noqa: F401
from metrics.m15_msi import m15_map_sharing_index  # noqa: F401
from metrics.m16_rr import m16_reversal_rate  # noqa: F401
