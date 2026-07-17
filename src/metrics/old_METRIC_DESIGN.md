# Metric Design Rationale

Design decisions, extensions, and open questions for COMPASS metrics.
This document is a living record of *why* metrics are defined the way they are,
complementing the per-metric API reference in `README.md`.

---

## M4 — CCR family: CCR, CCRB, CCRL

### Background

The original **M4 Collective Coverage Ratio (CCR)** measures what fraction of
the navigable environment the fleet has collectively *seen*, using the union of
agents' final belief maps:

$$\text{CCR} = \frac{\left|\bigcup_i B_i(T)\right|}{|G_{\text{free}}|}$$

This is already belief-based, but conflates two distinct phenomena:
1. **What agents believe about the map** — the full accumulated belief map
   $B_i(T)$ including information received via communication.
2. **What agents directly perceived** — the cells actually within each agent's
   field/distance of view (FoV/DoV) as it traversed its path.

Splitting CCR into two sub-metrics makes these phenomena separately observable
and enables controlled comparisons across communication-enabled vs. disabled
runs.

---

### CCRB — Collective Coverage Ratio (Belief)

$$\text{CCRB} = \frac{\left|\bigcup_i B_i(T)\right|}{|G_{\text{free}}|}$$

**Identical in formula to the current CCR** — the rename to CCRB makes the
"belief-based" origin explicit.  It captures *collective knowledge*, including:
- Cells the agent visited directly.
- Cells added to the belief map through communicated map fragments.
- Cells inferred through belief propagation.

**Use case:** Measures the fleet's aggregate situational awareness.
High CCRB with low CCRL means communication contributed substantially to
coverage; without comms the gap narrows.

**Implementation:** `m4_ccr.py` already computes CCRB.  A future rename or
alias `m4_ccrb` is the only change required.

---

### CCRL — Collective Coverage Ratio (Local perception)

$$\text{CCRL} = \frac{\left|\bigcup_i \mathcal{L}_i\right|}{|G_{\text{free}}|}$$

where $\mathcal{L}_i = \bigcup_{t=0}^{T} \text{DoV}(p_i(t))$ is the set of
all cells within agent $i$'s detection radius (`dov_cells`) at each step along
its actual trajectory.

**Interpretation:** What the fleet *physically swept* with its sensors,
independent of communication.  This is the lower bound on knowledge — an agent
with no comms but perfect local sensors achieves exactly CCRL.

**Key properties:**
- CCRL ≤ CCRB always (local perception ⊆ belief after comms).
- The gap $\Delta = \text{CCRB} - \text{CCRL}$ is a direct measure of
  *communication value* for coverage.
- In oracle runs CCRB = 1.0; CCRL can still be < 1.0 if the fleet's
  trajectories didn't physically sweep every free cell.
- CCRL is computable from trajectory + DoV only — no belief data required.

**Implementation plan:**
```python
# Pseudo-code
def m4_ccrl(result) -> float:
    gt = result.grid_obstacle_mask
    total_free = count_free(gt)
    union: set[tuple[int,int]] = set()
    for aid, path in result.paths.items():
        dov = result.agent_params[aid].dov_cells
        for (r, c) in path:
            union.update(cells_within_chebyshev(r, c, dov, gt))
    union_free = sum(1 for cell in union if gt[cell] != CELL_OBSTACLE)
    return union_free / total_free
```
Requires `result.agent_params[aid].dov_cells` and a
`cells_within_chebyshev(r, c, radius, gt)` helper.

**Status:** Planned — not yet implemented.

---

### Updated CCR (combined / renaming plan)

| Old key | New key | Formula | Notes |
|---------|---------|---------|-------|
| `M4_CCR` | `M4_CCRB` | $\|\bigcup B_i(T)\| / \|G_{\text{free}}\|$ | rename only |
| _(new)_ | `M4_CCRL` | $\|\bigcup \mathcal{L}_i\| / \|G_{\text{free}}\|$ | local sweep |
| _(new)_ | `M4_CCR_delta` | CCRB − CCRL | communication coverage gain |

The aggregator key `M4_CCR` will remain as an alias for CCRB for backward
compatibility with existing `episodes.parquet` files.

---

## M5 — BMA: updated rationale

### Current definition

**Belief-Map Accuracy (BMA)** computes a per-agent F1 score comparing the
agent's *binary obstacle prediction* ($\hat{B}_i(c) = B_i(c) > 0.5$) against
the ground-truth obstacle mask $G$:

$$\text{BMA}_i = \frac{2 \cdot \text{Prec}_i \cdot \text{Rec}_i}{\text{Prec}_i + \text{Rec}_i}$$

### Why BMA needs re-thinking

1. **Denominator scope.**  The current Recall denominator is $|G|$ (all
   obstacle cells on the grid).  An agent with a small FoV traversing one
   corner of the map cannot possibly achieve high recall — not because it made
   wrong predictions, but because it never encountered most of the grid.
   This unfairly penalises agents in large sparse maps.

2. **Explored-only accuracy.**  A more meaningful variant restricts evaluation
   to *explored* cells — cells that appear in $B_i(T)$ regardless of their
   predicted class:

   $$\text{BMA}_i^{\text{local}} = F_1\!\left(\hat{B}_i,\, G\right)
     \text{ restricted to } B_i(T)$$

   This measures: *"Of what the agent mapped, how accurate was it?"*

3. **CCRL complement.**  BMA should be paired with CCRL:
   - CCRL tells you *how much* of the environment was perceived.
   - BMA tells you *how accurately* what was perceived was classified.

### Planned update

Add `m5_bma_local(result)` alongside the existing `m5_belief_map_accuracy`:
- Precision and Recall computed only over cells in $B_i(T)$ (explored cells).
- Unobserved cells contribute neither TP/FP/FN.
- Fleet mean reported as `M5_BMA_local_mean` in aggregator.

The existing `M5_BMA_mean` (global recall) is **kept** for backward
compatibility and cross-run comparability.

**Status:** Planned — not yet implemented.

---

## DL — Detection Latency

### Definition

**Detection Latency (DL)** measures how quickly agents detect and correctly
classify the cells they encounter during navigation.

For each agent $i$ and each cell $c \in \mathcal{L}_i$ (locally perceived),
define the *first detection step*:

$$t_{\text{det}}(i, c) = \min\{t : c \in B_i(t)\}$$

Then:

$$\text{DL}_i = \frac{1}{|\mathcal{L}_i|} \sum_{c \in \mathcal{L}_i}
  \bigl(t_{\text{det}}(i, c) - t_{\text{first\_visit}}(i, c)\bigr)$$

where $t_{\text{first\_visit}}(i,c)$ is the first step at which cell $c$ falls
within agent $i$'s DoV.  In the ideal case $\text{DL}_i = 0$ (cell is added to
belief map immediately upon entering DoV).

### Why DL matters

- A high DL indicates that agents *see* cells but update their belief maps with
  a lag (e.g., due to communication delays or belief update rules).
- DL interacts with planning quality: agents re-planning with stale maps make
  suboptimal decisions even when the information eventually arrives.
- Fleet mean DL separates two causes of poor BMA:
  - **Accuracy problem:** agent observes a cell but classifies it wrongly → BMA ↓, DL low.
  - **Latency problem:** agent observes a cell but belief update is delayed → BMA ok eventually, DL ↑.

### Relationship to other metrics

| Metric | Measures |
|--------|---------|
| CCRL | *How much* of the env was swept by local sensors |
| BMA | *How accurately* explored cells were classified |
| DL | *How quickly* locally perceived cells were recorded in the belief |

Together CCR(L/B), BMA, and DL form a complete **belief quality triplet**.

### Implementation plan

Requires per-step belief map snapshots $B_i(t)$ — not currently stored in
aggregated data.  Would require either:
- Enabling belief-map logging at every step (high storage cost), or
- A surrogate: `dov_cells / agent_speed` as a static lower-bound proxy for DL.

**Status:** Defined — implementation blocked on per-step belief logging.

---

## M9 — COR: interpretation note

`COR = total_messages / (N × T)` is a *fleet-level* ratio.

**Why COR is not per-agent in MPM:**
`total_messages` is a fleet counter (same value for all agents in the same
episode).  Dividing by $N \times T$ normalises for fleet size and episode
duration, giving a messages-per-agent-per-step rate.

- COR → 1.0: every agent sends one message per step (theoretical max for
  the decentralised protocol).
- COR = 0: no communication (CBS oracle, or comms-disabled runs).
- COR in (0,1): partial communication — agents communicate selectively
  based on trust, distance, or TTL budget.

COR is not split per-agent because the underlying counter is not per-agent.
A future per-agent version would require per-agent message counters to be
logged, which are not in the current `steps_E*.parquet` schema.

---

## AL / AL_all duality in MPM (M2 PE)

This duality was discovered during integration testing.

### AL (success-only actual path length)

$$\text{AL}_i = \text{termination\_step}_i \quad \text{if nav\_success}_i = 1,
\quad \text{NaN otherwise}$$

Semantic: *the actual number of steps the agent took to reach its goal*.
Meaningful only for successful agents.

$$\text{PE}_i = \frac{\text{OL}_i}{\text{AL}_i}$$

### AL_all (episode-duration path length)

$$\text{AL\_all}_i = \text{total\_steps} \quad \forall i$$

**Why:** In the COMPASS simulator, every agent has exactly `total_steps` rows
in `steps_E*.parquet` regardless of when it terminated — the path array is
extended with the agent's final position for the remainder of the episode.
Therefore `len(paths[i]) - 1 = total_steps` for *all* agents, including stuck
and crashed ones.

This is why `M2_PE_mean` in `episodes.parquet` averages `OL / total_steps` over
all agents, not `OL / termination_step` over successful ones.

$$\text{PE\_all}_i = \frac{\text{OL}_i}{\text{total\_steps}}$$

$$\text{M2\_PE\_mean} = \frac{1}{N} \sum_i \text{PE\_all}_i
  \quad \text{(matches stored episodes.parquet value exactly)}$$

Use `PE` for per-agent navigation quality analysis (success agents only).
Use `PE_all` / `m2_pe_mean_all_from_mpm()` to replicate the stored episode metric.

---

## M10 — Noise Resilience (NR): definition, variants, and known issues

### Definition

**Noise Resilience** quantifies how steeply a fleet's performance degrades as
the communication-channel noise parameter $\sigma$ increases.  It is a
**batch-level** metric: it is undefined for a single episode and requires
multiple episodes at different $\sigma$ levels with all other conditions held
fixed.

Let $\mathbf{c} = (\text{experiment},\, \text{scenario},\, \text{aggregation},
\text{ttl},\, N,\, \text{regime})$ be a condition tuple, and let
$\bar{X}(\mathbf{c}, \sigma)$ be the mean of target metric $X$ over all seeds
at that $(\mathbf{c}, \sigma)$.  The Noise Resilience for metric $X$ is the
**negative OLS slope** of $\bar{X}$ against $\sigma$:

$$\text{NR}_X(\mathbf{c}) = -\frac{d\,\bar{X}}{d\sigma}\bigg|_{\mathbf{c}}$$

Concretely, with $K$ sigma levels $\{\sigma_k\}$ and corresponding means
$\{\bar{X}_k\}$:

$$\boxed{\text{NR}_X = -\hat{\beta}_1, \quad
  \hat{\beta}_1 = \frac{\displaystyle\sum_{k=1}^{K}
    (\sigma_k - \bar{\sigma})\,(\bar{X}_k - \bar{\bar{X}})}
    {\displaystyle\sum_{k=1}^{K} (\sigma_k - \bar{\sigma})^2}}$$

where $\bar{\sigma} = \tfrac{1}{K}\sum_k \sigma_k$ and
$\bar{\bar{X}} = \tfrac{1}{K}\sum_k \bar{X}_k$.

**Sign convention:** a *positive* $\text{NR}_X$ means $X$ decreases as $\sigma$
increases (the fleet degrades with noise).  $\text{NR}_X = 0$ means
$X$ is invariant to $\sigma$ — perfectly noise-resilient.

---

### Two variants

| Column | Target metric $X$ | Interpretation |
|--------|-------------------|----------------|
| `M10_NR` | $\overline{\text{NSR}}$ | Navigation-success degradation per unit $\sigma$ |
| `M10_NR_PE` | $\overline{\text{PE}}$ | Path-efficiency degradation per unit $\sigma$ |

Both are computed identically (OLS slope magnitude) but capture different
facets of robustness: `M10_NR` measures whether agents *arrive* at all;
`M10_NR_PE` measures whether agents that do arrive take longer routes.

---

### NR = NaN for all of E2 (expected, not a bug)

Experiment E2 holds $\sigma = 2$ fixed across all runs (a single sigma level).
The OLS estimator requires $K \geq 2$ distinct sigma values; with only one,
the denominator $\sum_k (\sigma_k - \bar{\sigma})^2 = 0$ and the slope is
undefined.  Consequently **all 900 E2 rows have** `M10_NR = NaN`.

This is by design: E2 is the *fixed-noise* experiment testing how fleet
architecture performs in a permanently noisy channel, not how performance
degrades across noise levels.

---

### NR = 0 for Regime A (real finding, not a bug)

In Regime A, the `broadcast()` function sends only `current_local_perception`
— the agent's freshly observed cells at the current step (typically $O(1)$ to
$O(\text{dov}^2)$ cells).  This payload is tiny compared to the full belief
map broadcast in Regime B.

For **SELF** aggregation mode, `fuse_belief()` immediately returns
`dict(local_perception)` and discards *all* received messages.  No matter how
large $\sigma$ is, the agent's belief is determined entirely by its own senses.

$$\text{SELF}: \quad B_i(t) = L_i(t)
  \implies \frac{d\,\bar{X}}{d\sigma} = 0
  \implies \text{NR}_X = 0$$

For **TRUST / UMEAN** in Regime A, the received payload is a small fresh-cell
fragment.  Noise displaces only a handful of cells; the effect on fleet-level
NSR across $\sigma \in \{0, 1, 2\}$ is negligible.

$$\text{Regime A, TRUST/UMEAN}: \quad
  \bar{\text{NSR}}(\sigma=0) \approx \bar{\text{NSR}}(\sigma=2)
  \implies \hat{\beta}_1 \approx 0 \implies \text{NR} \approx 0$$

**Interpretation:** Regime A is structurally noise-resilient because it shares
only fresh local observations (small, redundancy-tolerant payloads).

---

### Provenance bug in `channel.py` (fixed in this commit)

#### What was wrong

In the multi-hop relay loop, duplicate deliveries were suppressed by:

```python
already = any(m.provenance == relay_msg.provenance
              for m in received[receiver.agent_id])
```

`provenance` is the *path* set — the set of all agents that have handled the
message.  Two distinct routing paths from the **same original sender** $A$
produce *different* provenance sets:

- Path $A \to B \to C$: provenance at $C$ = $\{A, B\}$
- Path $A \to D \to C$: provenance at $C$ = $\{A, D\}$

Because $\{A,B\} \neq \{A,D\}$, both messages pass the duplicate check.
Agent $C$ receives **two separate (differently noised) copies** of $A$'s
original belief map.  With $N = 60$ agents and TTL = 5 there can be $O(N^2)$
distinct routing paths, causing the same information to arrive many times and
be fused multiple times — each copy with independent noise offsets.  The
practical effect: belief maps become spatially smeared, obstacle cells are
mis-classified, NSR plummets.

This exaggerated Regime B's noise sensitivity (the "NSR plummet"), making the
computed `M10_NR` values for Regime B artificially large.  The underlying
finding (Regime B is more noise-sensitive than Regime A) is **real**, but the
magnitude was inflated by this bug.

#### The fix

Add `origin_id: int` to `Message` — set once at broadcast time to the
original sender's ID, and **preserved unchanged** through all relay hops.
Change the dedup check to:

```python
already = any(m.origin_id == relay_msg.origin_id
              for m in received[receiver.agent_id])
```

Now a receiver accepts **at most one copy** of each original sender's
broadcast per timestep — whichever routing path arrives first — regardless
of the relay chain.

#### Impact on M10_NR values

After re-running experiments with the fix:
- Regime A: `NR ≈ 0` (unchanged — single-hop, small payloads).
- Regime B TRUST/UMEAN/REPUTATION: `NR > 0`, but **lower** than the buggy
  values (the genuine noise sensitivity remains; the artificial amplification
  is removed).
- SELF (all regimes): `NR = 0` (unchanged — ignores all received messages).

**Note:** existing `metrics_offline.parquet` files computed before this fix
have inflated `M10_NR` for Regime B.  Re-run the offline pipeline after
running new experiments with the patched simulator to obtain corrected values.

