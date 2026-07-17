# Metrics Module

Source of truth for per-episode metric computation (ACSOS 2026, §7).

Each metric lives in its own file `mXX_<name>.py`.  All functions accept an
`EpisodeResult` and return a scalar or per-agent dict.  The aggregator in
`aggregator.py` calls every metric and flattens the results into a flat dict
for the per-episode JSONL/Parquet rows.

**Minimum set** (outlines\_2 §7): M1, M2, M4, M5, M9, M10, M17, D1.
Extra metrics (M3, M6–M9, M11–M16, M18) provide complementary signal
and are always computed alongside the minimum set.

---

## Outlines\_2 Minimum Set (§7)

### M1 — Navigation Success Rate (NSR)

| | |
|---|---|
| **File** | `m1_nsr.py` |
| **Function** | `m1_nsr(result) -> float` |
| **Unit** | dimensionless ∈ [0, 1] |
| **Family** | Navigation quality |

$$\text{NSR} = \frac{1}{N} \sum_{i=1}^{N} \mathbf{1}\!\left[p_i(T) = g_i \;\wedge\; \nexists\,t: \mathrm{collision}_i(t)\right]$$

Primary success indicator. An agent contributes 1 only when it reaches its
goal cell *and* never collides.

---

### M2 — Path Efficiency (PE)

| | |
|---|---|
| **File** | `m2_pe.py` |
| **Function** | `m2_path_efficiency(result) -> dict[int, float]` |
| **Unit** | dimensionless ∈ (0, 1] |
| **Family** | Navigation quality |

$$\text{PE}_i = \frac{L^*_i}{L_i}$$

where $L^*_i$ is the Chebyshev (8-connected) optimal distance from start to
goal, and $L_i$ is the actual number of steps taken. A value of 1 is optimal;
lower values indicate detours. **Only successful agents are meaningful**; the
aggregator reports the fleet mean over successful agents.

---

### M4 — Collective Coverage Ratio (CCR)

| | |
|---|---|
| **File** | `m4_ccr.py` |
| **Function** | `m4_ccr(result) -> float` |
| **Unit** | dimensionless ∈ [0, 1] |
| **Family** | Cooperation quality |

$$\text{CCR} = \frac{\left|\bigcup_{i} B_i(T)\right|}{|G_{\mathrm{free}}|}$$

Fraction of navigable cells that appear in *any* agent's final belief map.
High CCR means the fleet collectively mapped most of the environment.
Oracle runs return 1.0 by definition.

> **Note:** The old (pre-2026) `M4` was the per-episode *crash rate*; that
> quantity is still recorded under the key `crash_rate` (non-M label).

---

### M5 — Belief-Map Accuracy (BMA)

| | |
|---|---|
| **File** | `m5_bma.py` |
| **Function** | `m5_belief_map_accuracy(result) -> dict[int, float]` |
| **Unit** | dimensionless ∈ [0, 1] |
| **Family** | Cooperation quality |

Per-agent F1 score against the ground-truth obstacle mask:

$$\text{BMA}_i = \frac{2 \cdot \text{Prec}_i \cdot \text{Rec}_i}{\text{Prec}_i + \text{Rec}_i}$$

with $\text{Prec}_i = |B_i(T) \cap G| / |B_i(T)|$ and
$\text{Rec}_i = |B_i(T) \cap G| / |G|$, where $G$ is the ground-truth set
of obstacle cells.

---

### M9 — Communication Overhead Ratio (COR)

| | |
|---|---|
| **File** | `m9_cor.py` |
| **Function** | `m9_comm_overhead(result) -> float` |
| **Unit** | messages / (agent · step) |
| **Family** | Communication |

$$\text{COR} = \frac{\text{total\_messages}}{N \times T}$$

Normalised message volume. Approaching 1 means every agent sent one message
per step; the theoretical decentralised upper bound.

---

### M10 — Noise Resilience (NR)

| | |
|---|---|
| **File** | `m10_nr.py` |
| **Function** | `m10_nr(result) -> float` |
| **Unit** | pp / noise-unit |
| **Family** | Self-organisation |

$$\text{NR}_X = -\frac{d X}{d \sigma}, \quad X \in \{\text{NSR},\, \text{PE}\}$$

Normalised degradation slope of NSR (or PE) with increasing noise sigma,
derived from the noisy-oracle batch (§5.2). **This is a batch-level metric**
requiring multiple episodes at different $\sigma$ values; it is computed
offline in `analysis/stats.py`.

At the per-episode level `m10_nr()` returns `nan` so that downstream
pipelines can identify the column and compute the slope post-hoc via
`groupby(["mode", "sigma"])`.

---

### M17 — Planning Latency (PL)

| | |
|---|---|
| **File** | `m17_pl.py` |
| **Function** | `m17_planning_latency(result) -> dict` |
| **Unit** | seconds |
| **Family** | Navigation quality |

$$\text{PL}_{\mathrm{dec}} = \sum_{i} \sum_{t} \Delta t_i^{A^*}(t)$$
$$\text{PLR} = \frac{\text{PL}_{\mathrm{CBS}}}{\text{PL}_{\mathrm{dec}}}$$

Returns three keys: `PL_dec_s` (cumulative decentralised A\* time),
`PL_CBS_s` (centralised CBS time, `nan` when inapplicable or timed out),
`PLR` (ratio). PLR > 1 means the CBS oracle is computationally more
expensive than the decentralised planner.

---

### D1 — Trust Accuracy (TA)

| | |
|---|---|
| **File** | `diagnostics.py` |
| **Function** | `d1_trust_accuracy(result) -> float` |
| **Unit** | dimensionless |
| **Family** | Diagnostic |

$$\text{TA} = \overline{\mathrm{TM}}_{\mathrm{success}} - \overline{\mathrm{TM}}_{\mathrm{crash}}$$

Difference in mean final trust value between agents that succeeded and agents
that crashed. Positive TA indicates the trust mechanism correctly assigns
lower trust to partners that contribute to crashes.

---

## Extra Metrics

These metrics are not in the outlines\_2 minimum set but provide useful
complementary signal. They are always computed and stored.

### M3 — Encounter Safety Rate (ESR)

| | |
|---|---|
| **File** | `m3_esr.py` |
| **Function** | `m3_encounter_safety(result, d_enc=3, d_safe=2) -> float` |
| **Unit** | dimensionless ∈ [0, 1] |

Fraction of encounter time-steps at which the inter-agent Chebyshev distance
satisfies $d \geq d_{\mathrm{safe}}$. An encounter is any pair with
$d \leq d_{\mathrm{enc}}$.

---

### M6 — Belief-Map Coverage (BMC)

| | |
|---|---|
| **File** | `m6_bmc.py` |
| **Function** | `m6_belief_map_coverage(result) -> dict[int, float]` |
| **Unit** | dimensionless ∈ [0, 1] |

Per-agent Jaccard similarity between perceived and ground-truth obstacle sets:

$$\text{BMC}_i = \frac{|\hat{B}_i(T) \cap G|}{|\hat{B}_i(T) \cup G|}$$

where $\hat{B}_i(T) = \{c \mid B_i(c) > 0.5\}$.

---

### M7 — Belief Entropy (ENT)

| | |
|---|---|
| **File** | `m7_entropy.py` |
| **Function** | `m7_entropy(result) -> dict[int, float]` |
| **Unit** | bits |

Mean binary Shannon entropy of the final belief map per agent:

$$H_i = -\frac{1}{|B_i|}\sum_{c} \bigl[b_c \log_2 b_c + (1-b_c) \log_2(1-b_c)\bigr]$$

High entropy → uncertain beliefs; low entropy → confident map.

---

### M8 — Consensus Variation (CV)

| | |
|---|---|
| **File** | `m8_cv.py` |
| **Function** | `m8_consensus_variation(result) -> float` |
| **Unit** | variance |

Mean variance of cell belief values across agents, over all cells observed by
≥ 2 agents. High CV → agents disagree on the map; low CV → consensus.

---

### M11 — Trust-Reputation Consistency (CRep)

| | |
|---|---|
| **File** | `m11_crep.py` |
| **Function** | `m11_crep(result) -> float` |
| **Unit** | normalised L2 distance |

Mean normalised Euclidean distance between agent $i$'s trust map and each
neighbour $j$'s reputation map, over co-observed agents. Low CRep → local
trust estimates are consistent with shared reputation records.

---

### M12 — Reputation Stability (SRep)

| | |
|---|---|
| **File** | `m12_srep.py` |
| **Function** | `m12_srep(result) -> float` |
| **Unit** | normalised L2 distance |

Mean pairwise normalised distance between different agents' final reputation
maps. Low SRep → fleet has converged on a consistent global reputation state.

---

### M13 — Success-weighted Path Length (SPL)

| | |
|---|---|
| **File** | `m13_spl.py` |
| **Function** | `m13_spl(result) -> float` |
| **Unit** | dimensionless ∈ [0, 1] |

$$\text{SPL} = \frac{1}{N} \sum_{i} S_i \cdot \frac{L^*_i}{\max(L_i, L^*_i)}$$

Penalises both failure ($S_i=0$) and path inefficiency jointly. A stricter
version of M2 PE that includes failed agents in the average.

---

### M14 — Connected Components (CC)

| | |
|---|---|
| **File** | `m14_cc.py` |
| **Function** | `m14_connected_components(result) -> list[int]` |
| **Unit** | count |

Number of active agents at each time step (proxy for fleet connectivity over
the episode). Aggregated to mean in the output dict.

---

### M15 — Map Sharing Index (MSI)

| | |
|---|---|
| **File** | `m15_msi.py` |
| **Function** | `m15_map_sharing_index(result) -> float` |
| **Unit** | dimensionless ∈ [0, 1] |

Mean pairwise Jaccard overlap of final belief maps:

$$\text{MSI} = \frac{2}{N(N-1)} \sum_{i<j} \frac{|B_i \cap B_j|}{|B_i \cup B_j|}$$

High MSI → agents received and integrated each other's maps; low MSI →
isolated belief maps.

---

### M16 — Reversal Rate (RR)

| | |
|---|---|
| **File** | `m16_rr.py` |
| **Function** | `m16_reversal_rate(result) -> float` |
| **Unit** | reversals / step |

Fraction of steps that are direction reversals (agent moves back to the cell
it came from). High RR indicates oscillation or deadlock-recovery behaviour.

---

### M18 — Intra-fleet Path Divergence (IPD)

| | |
|---|---|
| **File** | `m18_ipd.py` |
| **Function** | `m18_ipd(result) -> float` |
| **Unit** | cells (Fréchet distance) |

$$\text{IPD} = \frac{2}{N(N-1)} \sum_{i<j} d_F(\pi_i, \pi_j)$$

where $d_F$ is the discrete Fréchet distance (from `analysis/similarity/core.py`).
Measures how spatially diverse the fleet's trajectories are within a single
episode. High IPD → agents used very different routes; low IPD → herding.
Returns `nan` when fewer than 2 agents have paths of length ≥ 2.

---

## Diagnostics

### D1 — Trust Accuracy (TA)

See minimum-set entry above.

---

### D2 — Reputation Convergence (RCS)

| | |
|---|---|
| **File** | `diagnostics.py` |
| **Function** | `d2_reputation_convergence(result) -> float` |

Placeholder — requires per-step reputation traces. Returns 0.0 until
trace logging is enabled.

---

### D3 — Effective Belief Utilisation (EBU)

| | |
|---|---|
| **File** | `diagnostics.py` |
| **Function** | `d3_effective_belief_utilisation(result) -> float` |

Fraction of path cells that appear in the agent's own belief map:

$$\text{EBU} = \frac{\sum_i \sum_t \mathbf{1}[p_i(t) \in B_i(T)]}{\sum_i |{\pi_i}|}$$

High EBU → agents navigated through cells they had already mapped.

---

### D4 — Communication Utility Ratio (CUR)

| | |
|---|---|
| **File** | `diagnostics.py` |
| **Function** | `d4_communication_utility(result) -> float` |

$\text{CUR} = \text{MSI} \times \text{NSR}$. A joint score that is high only
when both map sharing and navigation succeed.

---

### D5 — Network Reach proxy (NR\_proxy)

| | |
|---|---|
| **File** | `diagnostics.py` |
| **Function** | `d5_network_reach(result) -> float` |
| **Unit** | dimensionless ∈ [0, 1] |

Per-episode proxy for the batch-level M10 NR. Returns the mean fraction of
other fleet members that agent $i$ has contacted with meaningful trust updates
($|TM_i(j) - 0.5| > 0.01$). **Not** the same as the paper's Noise Resilience
slope; use `analysis/stats.py` to compute the actual NR from a sigma sweep.

---

## Aggregator Key Reference

| Aggregator key | Metric | Type |
|---|---|---|
| `M1_NSR` | Navigation Success Rate | float |
| `M2_PE_mean` | Path Efficiency (fleet mean) | float |
| `M3_ESR` | Encounter Safety Rate | float |
| `M4_CCR` | Collective Coverage Ratio | float |
| `M5_BMA_mean` | Belief-Map Accuracy (fleet mean) | float |
| `M6_BMC_mean` | Belief-Map Coverage (fleet mean) | float |
| `M7_ENT_mean` | Belief Entropy (fleet mean) | float |
| `M8_CV` | Consensus Variation | float |
| `M9_COR` | Communication Overhead Ratio | float |
| `M10_NR` | Noise Resilience | nan (batch-only) |
| `M11_CRep` | Trust-Reputation Consistency | float |
| `M12_SRep` | Reputation Stability | float |
| `M13_SPL` | Success-weighted Path Length | float |
| `M14_CC_mean` | Connected Components (mean) | float |
| `M15_MSI` | Map Sharing Index | float |
| `M16_RR` | Reversal Rate | float |
| `M17_PL_dec` | Decentralised planning time | float (s) |
| `M17_PL_CBS` | CBS planning time | float (s) or nan |
| `M17_PLR` | Planning Latency Ratio | float or nan |
| `M18_IPD` | Intra-fleet Path Divergence | float (cells) or nan |
| `crash_rate` | Fraction of crashed agents | float |
| `stuck_rate` | Fraction of stuck agents | float |
| `D1_TA` | Trust Accuracy | float |
| `D2_RCS` | Reputation Convergence | float |
| `D3_EBU` | Effective Belief Utilisation | float |
| `D4_CUR` | Communication Utility Ratio | float |
| `D5_NR_proxy` | Network Reach proxy | float |
