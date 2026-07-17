"""Aggregate all per-metric modules into a single flat dict (§7).

This module is the single source of truth for metric computation.  It
imports each metric from its own ``m*.py`` module (and ``diagnostics.py``
for D1–D4) and flattens the results into a dictionary suitable for the
JSONL + Parquet per-episode rows.

All functions are pure: given an ``EpisodeResult`` they return the same
dict.  This makes it safe to recompute metrics offline directly from the
stored ``metrics.parquet`` / raw episode logs without re-running the
simulator (see ``src/runner/recompute_metrics.py``).
"""

from __future__ import annotations

import numpy as np

from metrics.diagnostics import (
    d1_trust_accuracy,
    d2_reputation_convergence,
    d3_effective_belief_utilisation,
    d4_communication_utility,
    d5_network_reach,
)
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
from metrics.m18_ipd import m18_ipd
from metrics.m11_crep import m11_crep
from metrics.m12_srep import m12_srep
from metrics.m13_spl import m13_spl
from metrics.m14_cc import m14_connected_components
from metrics.m15_msi import m15_map_sharing_index
from metrics.m16_rr import m16_reversal_rate
from metrics.m17_pl import m17_planning_latency
from runner.episode import EpisodeResult
from utils.config import AgentStatus

# Sentinel used by the CBS wrapper to signal "solver timed out".  The
# numerical value is the configured ``cfg.oracle.timeout_s`` so that
# downstream analysis can treat it uniformly; it must be kept in sync
# with ``configs/experiment.yaml``.
CBS_TIMEOUT_SENTINEL_S = 300.0


def compute_all_metrics(
    result: EpisodeResult, d_enc: int = 3, d_safe: int = 2
) -> dict:
    """Compute all paper metrics for a single ``EpisodeResult``."""
    pe = m2_path_efficiency(result)
    bma = m5_belief_map_accuracy(result)
    bmc = m6_belief_map_coverage(result)
    ent = m7_entropy(result)
    pl = m17_planning_latency(result, CBS_TIMEOUT_SENTINEL_S)

    n = result.n_agents
    crash_rate = sum(
        1 for s in result.statuses.values() if s == AgentStatus.CRASH.value
    ) / n if n > 0 else 0.0
    stuck_rate = sum(
        1 for s in result.statuses.values() if s == AgentStatus.STUCK.value
    ) / n if n > 0 else 0.0

    return {
        # ─── Navigation & safety ───────────────────────────────────────
        "M1_NSR": m1_nsr(result),
        "M2_PE_mean": float(np.mean(list(pe.values()))) if pe else 0.0,
        "M3_ESR": m3_encounter_safety(result, d_enc, d_safe),
        "M4_CCR": m4_ccr(result),
        # ─── Belief-map quality ────────────────────────────────────────
        "M5_BMA_mean": float(np.mean(list(bma.values()))) if bma else 0.0,
        "M6_BMC_mean": float(np.mean(list(bmc.values()))) if bmc else 0.0,
        "M7_ENT_mean": float(np.mean(list(ent.values()))) if ent else 0.0,
        "M8_CV": m8_consensus_variation(result),
        # ─── Communication ─────────────────────────────────────────────
        "M9_COR": m9_comm_overhead(result),
        "M10_NR": m10_nr(result),  # nan per-episode; computed in analysis
        # ─── Trust / reputation ────────────────────────────────────────
        "M11_CRep": m11_crep(result),
        "M12_SRep": m12_srep(result),
        # ─── Efficiency ────────────────────────────────────────────────
        "M13_SPL": m13_spl(result),
        "M14_CC_mean": float(np.mean(m14_connected_components(result))),
        "M15_MSI": m15_map_sharing_index(result),
        "M16_RR": m16_reversal_rate(result),
        # ─── Planning latency (M17) ────────────────────────────────────
        "M17_PL_dec": pl["PL_dec_s"],
        "M17_PL_CBS": pl["PL_CBS_s"],
        "M17_PLR": pl["PLR"],
        # ─── Episode counts (legacy) ───────────────────────────────────
        "crash_rate": crash_rate,
        "stuck_rate": stuck_rate,
        # ─── Intra-fleet path divergence (M18) ────────────────────────
        "M18_IPD": m18_ipd(result),
        # ─── Diagnostics (D1–D5) ───────────────────────────────────────
        "D1_TA": d1_trust_accuracy(result),
        "D2_RCS": d2_reputation_convergence(result),
        "D3_EBU": d3_effective_belief_utilisation(result),
        "D4_CUR": d4_communication_utility(result),
        "D5_NR_proxy": d5_network_reach(result),
        # ─── Condition columns ─────────────────────────────────────────
        "architecture": result.spec.architecture,
        "experiment": result.spec.experiment,
        "regime": result.spec.regime,
        "scenario": result.spec.scenario,
        "aggregation": result.spec.aggregation,
        "ttl_payload": result.spec.ttl_payload,
        "fleet_size": result.spec.fleet_size,
        "sigma": result.spec.sigma,
        "seed_index": result.spec.seed_index,
        "total_steps": result.total_steps,
        "total_messages": result.total_messages,
    }
