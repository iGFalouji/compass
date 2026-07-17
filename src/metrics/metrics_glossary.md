# COMPASS Metrics Glossary

This glossary is aligned with the current code implementation in `compass/src/metrics` and formatted for direct paper usage.

---

## Global notation

- $N$: number of agents in an episode.
- $T$: episode duration in steps (`total_steps`).
- $i,j,a,b$: agent indices.
- $t$: step index.
- $\pi_i=(p_i(0),\dots,p_i(T_i))$: trajectory of agent $i$ up to termination step $T_i$.
- $p_i(t)$: position of agent $i$ at step $t$.
- $s_i, g_i$: start and goal of agent $i$.
- $L_i=|\pi_i|-1$: realized path length in steps.
- $L_i^*=\max\left(|r_i^s-r_i^g|,|c_i^s-c_i^g|\right)$: Chebyshev shortest path length.
- $B_i(T)$: final sparse belief map of agent $i$.
- $K_i=\{c\mid c\in\mathrm{keys}(B_i(T))\}$: represented cells in $B_i(T)$.
- $O$: set of ground-truth static obstacle cells.
- $G_{\mathrm{free}}$: set of ground-truth free cells.
- $\hat O_i=\{c\in K_i\mid B_i(T,c)>0.5\}$: predicted obstacle set.
- $\sigma$: communication noise level.
- $TM_i(j)$: final trust score assigned by $i$ to $j$.
- $RP_i(j)$: final reputation score held by $i$ for $j$.
- $d_{ij}(t)$: Chebyshev distance between agents $i$ and $j$ at step $t$.
- $d_{\mathrm{enc}}$: encounter threshold used by M3 (default $3$ cells).
- $d_{\mathrm{safe}}$: minimum acceptable separation during encounters in M3 (default $2$ cells).
- $R^{\mathrm{colreg}}_{ij}$: pairwise COLREG encounter radius used online for proactive conflict detection, with
  $R^{\mathrm{colreg}}_{ij}=\max(\rho_i,\rho_j)$ and $\rho_i=\texttt{encounter\_radius\_cells}$ of agent $i$.
- $h_{\infty}(n)$: Chebyshev heuristic term in SA*.
- $\epsilon_{\mathrm{tie}}$: Euclidean tie-break weight in SA* (implementation constant $10^{-4}$).

Important scope: map-accuracy metrics compare against static obstacle ground truth only.

---

## M1 — Navigation Success Rate (NSR)

$$
\mathrm{NSR}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\mathrm{status}_i=\texttt{success}]
$$

- **Interpretation:** fraction of agents that reach goals successfully.
- **Possible values:** $[0,1]$ (0: no agent succeeds, 1: all agents succeed).
- **Ideal direction:** higher.
- **Meaning:** mission completion quality.
- **Primary failure mode:** unsuccessful navigation (crash/stuck outcomes).

## M2 — Path Efficiency (PE)

$$
\mathrm{PE}_i=\frac{L_i^*}{L_i},\qquad
\mathrm{M2\_PE\_mean}=\frac{1}{N}\sum_{i=1}^{N}\mathrm{PE}_i
$$

- **Interpretation:** directness of realized paths relative to shortest 8-connected paths.
- **Possible values:** nominally $(0,1]$ per successful trajectory; fleet mean is typically in $[0,1]$. Values near 1 indicate near-shortest paths, values near 0 indicate long detours.
- **Ideal direction:** higher (bounded by $1$ in nominal cases).
- **Meaning:** routing efficiency under perception and coordination constraints.
- **Primary failure mode:** detours, oscillations, and inefficient trajectories.

## M3 — Encounter Safety Rate (ESR)

$$
\mathrm{ESR}=
\frac{\#\{(i,j,t)\mid d_{ij}(t)\le d_{\mathrm{enc}}\wedge d_{ij}(t)\ge d_{\mathrm{safe}}\}}
{\#\{(i,j,t)\mid d_{ij}(t)\le d_{\mathrm{enc}}\}}
$$

- **Interpretation:** safety margin quality during close encounters.
- **Possible values:** $[0,1]$; by convention $\mathrm{ESR}=1$ when no encounters occur (empty denominator case).
- **Ideal direction:** higher.
- **Meaning:** ability to keep safe distance when interactions occur.
- **Primary failure mode:** unsafe proximity management in encounters.

### M3 parameter semantics ($d_{\mathrm{enc}}$, $d_{\mathrm{safe}}$)

- **$d_{\mathrm{enc}}$ (encounter gate):** defines when a pair-time sample is counted as an encounter event. If $d_{ij}(t)\le d_{\mathrm{enc}}$, the sample enters the denominator.
- **$d_{\mathrm{safe}}$ (safety margin):** defines when an encounter sample is considered safe. Among encounter samples, only those with $d_{ij}(t)\ge d_{\mathrm{safe}}$ enter the numerator.
- **Operational interpretation:** evaluates "quality inside close interactions," not global clearance. It is therefore conditional on encounter occurrence.
- **Current defaults:** $d_{\mathrm{enc}}=3$ and $d_{\mathrm{safe}}=2$ cells in metric computation.

### Relationship to online COLREG conflict handling

- **Different roles:** M3 is an offline evaluation metric over full trajectories, while COLREG is an online action-resolution mechanism executed every simulation step.
- **COLREG trigger distance:** online conflict detection uses Euclidean pair distance and a pairwise adaptive threshold
  $R^{\mathrm{colreg}}_{ij}=\max(\rho_i,\rho_j)$, where $\rho_i$ is each agent's configured encounter radius.
- **Default alignment:** with default archetypes $\rho_i=3$, the online trigger scale is numerically aligned with M3's default $d_{\mathrm{enc}}=3$, but the semantics differ (Euclidean online trigger vs Chebyshev metric distance in M3).
- **Safety meaning:** $d_{\mathrm{safe}}$ is currently used by M3 only; it does not directly gate the COLREG resolver.

## COLREG implementation (to include in the paper)

The decentralized step pipeline applies SA* first (per-agent intended action), then applies COLREG conflict resolution in one deterministic pass before movement execution. A pair is processed if either (i) both planned next positions coincide, or (ii) the pair is already within the encounter region.

### Rule classification and give-way selection

- **Rule 13 (Overtaking):** if one vessel approaches from astern with near-parallel heading, the overtaker gives way.
- **Rule 14 (Head-on):** both vessels are assigned as give-way and are redirected toward starboard alternatives.
- **Rule 15 (Crossing):** vessel with the other on its starboard side gives way.
- **Fallback:** when geometry is ambiguous/non-decisive, the smaller `agent_id` yields.

### Deterministic action cascade for give-way vessels

For each give-way vessel, the planned action is replaced via:

$$
\text{starboard90} \;\rightarrow\; \text{starboard45} \;\rightarrow\; \text{port45} \;\rightarrow\; \text{stay}.
$$

The first in-bounds and currently unoccupied candidate is selected; otherwise `stay` is enforced as a safe terminal action.

### Practical implementation notes

- Conflict pairs are built first; all give-way ids are collected, then resolved in sorted id order for determinism.
- Stand-on vessels keep their original SA* action.
- Oracle/CBS mode bypasses COLREG because conflict-free joint plans are precomputed.

## M4 — Collective Coverage Ratio (CCR)

$$
\mathrm{CCR}=\frac{\left|\left(\bigcup_{i=1}^{N}K_i\right)\cap G_{\mathrm{free}}\right|}{|G_{\mathrm{free}}|}
$$

- **Interpretation:** fraction of true free space represented by at least one agent.
- **Possible values:** $[0,1]$ (0: no true free-space coverage, 1: full free-space coverage).
- **Ideal direction:** higher.
- **Meaning:** fleet-level situational coverage.
- **Primary failure mode:** poor collective map coverage.

## M5 — Belief Map Accuracy (BMA, F1)

$$
\mathrm{Prec}_i=\frac{TP_i}{TP_i+FP_i},\qquad
\mathrm{Rec}_i=\frac{TP_i}{TP_i+FN_i},\qquad
\mathrm{BMA}_i=\frac{2\,\mathrm{Prec}_i\,\mathrm{Rec}_i}{\mathrm{Prec}_i+\mathrm{Rec}_i}
$$

$$
\overline{\mathrm{BMA}}=\frac{1}{N}\sum_{i=1}^{N}\mathrm{BMA}_i
$$

with
$$
TP_i=|\hat O_i\cap O|,\quad FP_i=|\hat O_i\setminus O|,\quad FN_i=|O\setminus \hat O_i|.
$$

- **Interpretation:** final obstacle classification quality of beliefs against the **ground-truth static obstacle set** $O$.
- **Possible values:** $[0,1]$ (0: no precision/recall overlap with true static obstacles, 1: perfect static-obstacle classification).
- **Ideal direction:** higher.
- **Meaning:** correctness of obstacle/non-obstacle belief decisions for static obstacles (dynamic objects are not part of this label set).
- **Primary failure mode:** false alarms and missed obstacles.
- **Code caveat:** BMA is explicitly evaluated on static obstacles only via $O$.

## M6 — Belief Map Coverage (BMC, Jaccard)

$$
\mathrm{BMC}_i=\frac{|\hat O_i\cap O|}{|\hat O_i\cup O|},\qquad
\mathrm{M6\_BMC\_mean}=\frac{1}{N}\sum_{i=1}^{N}\mathrm{BMC}_i
$$

- **Interpretation:** overlap between predicted and true static obstacle sets.
- **Possible values:** $[0,1]$ (0: disjoint sets, 1: exact set match).
- **Ideal direction:** higher.
- **Meaning:** set-level map agreement for obstacles.
- **Primary failure mode:** incomplete or over-extended obstacle maps.

## M7 — Belief Entropy (ENT)

$$
H_i=-\frac{1}{|K_i|}\sum_{c\in K_i}\left[b_{i,c}\log_2 b_{i,c}+(1-b_{i,c})\log_2(1-b_{i,c})\right]
$$

$$
\mathrm{M7\_ENT\_mean}=\frac{1}{N}\sum_{i=1}^{N}H_i
$$

- **Interpretation:** uncertainty level in represented beliefs.
- **Possible values:** $[0,1]$ bits/cell for Bernoulli entropy with $\log_2$; 0 indicates fully certain beliefs (0 or 1), 1 indicates maximally uncertain beliefs (0.5).
- **Ideal direction:** lower (if accuracy is maintained).
- **Meaning:** confidence profile of the internal world model.
- **Primary failure mode:** indecisive beliefs under ambiguity/noise.

## M8 — Consensus Variation (CV)

Let $\mathcal{C}_2=\{c\mid c\text{ represented by at least two agents}\}$.

$$
\mathrm{CV}=\frac{1}{|\mathcal{C}_2|}\sum_{c\in\mathcal{C}_2}\mathrm{Var}_i\big(b_i(c)\big)
$$

- **Interpretation:** cross-agent disagreement on shared cell beliefs.
- **Possible values:** non-negative, typically $[0,0.25]$ for Bernoulli-valued beliefs (maximum variance at mean belief 0.5).
- **Ideal direction:** lower.
- **Meaning:** consensus quality of distributed perception.
- **Primary failure mode:** inconsistent shared world models.

## M9 — Communication Overhead Ratio (COR)

$$
\mathrm{COR}=\frac{\mathrm{total\_messages}}{N\cdot T}
$$

- **Interpretation:** normalized messaging load per agent-step.
- **Possible values:** $[0,\infty)$; 0 means no messaging, larger values indicate heavier communication per agent-step.
- **Ideal direction:** lower (subject to quality constraints).
- **Meaning:** communication cost of coordination/perception sharing.
- **Primary failure mode:** communication explosion/inefficiency.

## M10 — Noise Resilience (NR, batch-level)

For $X\in\{\mathrm{NSR},\mathrm{PE}\}$:

$$
\mathrm{NR}_X=-\hat\beta_1,
$$

where $\hat\beta_1$ is the slope from regressing condition means of $X$ on noise levels $\sigma$.

Equivalent interpretation form:
$$
\mathrm{NR}_X\approx-\frac{d\,\overline{X}}{d\sigma}.
$$

- **Interpretation:** performance degradation rate under increasing communication noise.
- **Possible values:** unbounded real-valued slope-derived quantity; values near 0 indicate low sensitivity, larger positive values indicate stronger degradation, negative values indicate apparent improvement with noise (usually a statistical artifact or regime effect).
- **Ideal direction:** closer to $0$ (less degradation).
- **Meaning:** robustness of navigation quality to communication perturbation.
- **Primary failure mode:** rapid quality collapse with noise.

## M11 — Trust-Reputation Consistency (CRep)

$$
\mathrm{CRep}=\mathrm{mean}_{i,\,j\neq i}
\left(\frac{\|TM_i(\Omega_{ij})-RP_j(\Omega_{ij})\|_2}{\sqrt{|\Omega_{ij}|}}\right)
$$

where $\Omega_{ij}$ is the index set shared by both vectors.

- **Interpretation:** alignment between local trust and propagated reputation views.
- **Possible values:** $[0,\infty)$ as a normalized Euclidean disagreement; 0 is perfect agreement.
- **Ideal direction:** lower.
- **Meaning:** internal consistency of reliability modeling.
- **Primary failure mode:** contradictory trust vs reputation assessments.

## M12 — Reputation Stability (SRep)

$$
\mathrm{SRep}=\mathrm{mean}_{a<b}
\left(\frac{\|RP_a(\Omega_{ab})-RP_b(\Omega_{ab})\|_2}{\sqrt{|\Omega_{ab}|}}\right)
$$

where $\Omega_{ab}$ is the shared index set between $RP_a$ and $RP_b$.

- **Interpretation:** cross-agent convergence of reputation maps.
- **Possible values:** $[0,\infty)$ as pairwise normalized Euclidean disagreement; 0 means full agreement among agents.
- **Ideal direction:** lower.
- **Meaning:** stability and agreement of collective reputation.
- **Primary failure mode:** fragmented or unstable social reliability model.

## M13 — Success-weighted Path Length (SPL)

$$
\mathrm{SPL}=\frac{1}{N}\sum_{i=1}^{N}S_i\cdot\frac{L_i^*}{\max(L_i,L_i^*)},\qquad S_i\in\{0,1\}
$$

- **Interpretation:** joint score combining completion and path efficiency.
- **Possible values:** $[0,1]$ (0: no successful/efficient completion, 1: all agents succeed on shortest-length-equivalent paths).
- **Ideal direction:** higher.
- **Meaning:** compact effectiveness metric penalizing both failure and inefficiency.
- **Primary failure mode:** low completion and/or inefficient successful trajectories.

## M14 — Active-Agent Proxy ($\mathrm{M14\_CC\_mean}$)

$$
CC(t)=\max\big(1,\#\text{active agents at }t\big),\qquad
\mathrm{M14\_CC\_mean}=\frac{1}{T}\sum_{t=1}^{T}CC(t)
$$

- **Interpretation:** persistence of active agents over time.
- **Possible values:** $[1,N]$ because of the $\max(1,\cdot)$ floor in $CC(t)$; higher values indicate more simultaneous active agents on average.
- **Ideal direction:** context-dependent.
- **Meaning:** activity-level proxy (not graph connectivity).
- **Primary failure mode:** early drop-out concentration.

## M15 — Map Sharing Index (MSI)

$$
\mathrm{MSI}=\frac{2}{N(N-1)}\sum_{i<j}\frac{|K_i\cap K_j|}{|K_i\cup K_j|}
$$

- **Interpretation:** pairwise overlap of represented map cells.
- **Possible values:** $[0,1]$ (0: no overlap across agent map supports, 1: identical supports for all pairs).
- **Ideal direction:** higher.
- **Meaning:** degree of shared situational representation.
- **Primary failure mode:** isolated/private maps with little sharing effect.

## M16 — Reversal Rate (RR)

$$
\mathrm{RR}=\frac{\sum_{i=1}^{N}\mathrm{reversals}_i}{\sum_{i=1}^{N}L_i}
$$

- **Interpretation:** oscillation/backtracking intensity.
- **Possible values:** $[0,1]$ in typical counting schemes where reversals cannot exceed total executed steps; 0 means no reversals.
- **Ideal direction:** lower.
- **Meaning:** planner stability under local uncertainty/conflicts.
- **Primary failure mode:** oscillatory indecision and local deadlock behavior.

## M17 — Planning Latency

$$
\mathrm{PL}_{\mathrm{dec}}=\sum_{i=1}^{N}\sum_{t=1}^{T}\Delta t_i^{A^*}(t),
\qquad
\mathrm{PL}_{\mathrm{CBS}}=\text{episode-level CBS wall time},
$$

$$
\mathrm{PLR}=\frac{\mathrm{PL}_{\mathrm{CBS}}}{\mathrm{PL}_{\mathrm{dec}}}
$$

- **Interpretation:** computational burden and scalability contrast.
- **Possible values:** $\mathrm{PL}_{\mathrm{dec}}>0$, $\mathrm{PL}_{\mathrm{CBS}}>0$ (time units), and $\mathrm{PLR}\in(0,\infty)$ when both are defined.
- **Ideal direction:** lower latency; $\mathrm{PLR}$ interpreted comparatively.
- **Meaning:** runtime feasibility and scalability of planning approaches.
- **Primary failure mode:** compute bottlenecks and centralized infeasibility/timeouts.

## M18 — Intra-fleet Path Divergence (IPD)

$$
\mathrm{IPD}=\frac{2}{N(N-1)}\sum_{i<j}d_F(\pi_i,\pi_j)
$$

where $d_F$ is discrete Fr\'echet distance.

- **Interpretation:** spatial diversity of trajectories within a fleet.
- **Possible values:** $[0,\infty)$ for discrete Fr\'echet-based distances; 0 indicates identical trajectories under the chosen distance.
- **Ideal direction:** context-dependent.
- **Meaning:** degree of route diversity vs route convergence.
- **Primary failure mode:** undesirable herding (too low) or incoherent dispersion (too high).

---

## Additional outputs (non-$M$)

## crash_rate

$$
\mathrm{crash\_rate}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\mathrm{status}_i=\texttt{crash}]
$$

- **Interpretation:** fraction of agents ending in crash.
- **Possible values:** $[0,1]$.
- **Ideal direction:** lower.
- **Meaning:** direct safety failure incidence.
- **Primary failure mode:** collision-related mission failure.

## stuck_rate

$$
\mathrm{stuck\_rate}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[\mathrm{status}_i=\texttt{stuck}]
$$

- **Interpretation:** fraction of agents ending stuck.
- **Possible values:** $[0,1]$.
- **Ideal direction:** lower.
- **Meaning:** inability to complete due to deadlock/pathing issues.
- **Primary failure mode:** non-progress termination.

---

## Diagnostics ($D$)

## D1 — Trust Accuracy (TA)

$$
\mathrm{TA}=\overline{TM}_{\mathrm{success}}-\overline{TM}_{\mathrm{crash}}
$$

- **Interpretation:** whether trust differentiates successful from crashed outcomes.
- **Possible values:** typically bounded by trust scale; with trust in $[0,1]$, $\mathrm{TA}\in[-1,1]$.
- **Ideal direction:** higher.
- **Meaning:** discrimination quality of trust dynamics.
- **Primary failure mode:** trust not reflecting behavioral reliability.

## D2 — Reputation Convergence (RCS)

Current code returns constant $0.0$ (placeholder).

- **Interpretation:** currently non-informative.
- **Possible values:** fixed at $0.0$ in current code (placeholder behavior).
- **Ideal direction:** not applicable in current implementation.
- **Meaning:** placeholder for future convergence diagnostic.
- **Primary failure mode:** metric unavailable for evidence.

## D3 — Effective Belief Utilisation (EBU)

$$
\mathrm{EBU}=\frac{\sum_i\sum_t\mathbf{1}[p_i(t)\in K_i]}{\sum_i|\pi_i|}
$$

- **Interpretation:** fraction of traversed cells represented in own final belief.
- **Possible values:** $[0,1]$.
- **Ideal direction:** higher.
- **Meaning:** practical usage of represented belief during navigation.
- **Primary failure mode:** navigation over poorly represented space.

## D4 — Communication Utility Ratio (CUR)

$$
\mathrm{CUR}=\mathrm{MSI}\cdot\mathrm{NSR}
$$

- **Interpretation:** joint utility of sharing and mission success.
- **Possible values:** $[0,1]$ as product of two $[0,1]$ terms ($\mathrm{MSI}$ and $\mathrm{NSR}$).
- **Ideal direction:** higher.
- **Meaning:** communication benefit only when sharing and outcomes are both good.
- **Primary failure mode:** high sharing without performance gain, or vice versa.

## D5 — Network Reach Proxy ($\mathrm{NR}_{\mathrm{proxy}}$)

$$
\mathrm{NR}_{\mathrm{proxy}}=
\frac{1}{N}\sum_{i=1}^{N}\frac{1}{N-1}\sum_{j\ne i}
\mathbf{1}\left(|TM_i(j)-0.5|>0.01\right)
$$

- **Interpretation:** trust-update reachability proxy across peers.
- **Possible values:** $[0,1]$ (0: no peer trust updates beyond near-prior, 1: all peers updated for all agents).
- **Ideal direction:** higher.
- **Meaning:** fraction of peers with non-prior trust updates.
- **Primary failure mode:** weak information diffusion in trust network.

---

## Recommended reporting categories (for 26ACSOS paper)

- **Primary claims:** $M1$, $M2$, $M3$, $M5$, $M9$, $M10$, $M17$ (with $\mathrm{PL}_{\mathrm{dec}}$ and $\mathrm{PL}_{\mathrm{CBS}}$), plus `crash_rate`, `stuck_rate`.
- **Supporting evidence:** $M4$, $M8$, $M13$, $M15$, $D1$, $D3$, $D4$.
- **Do not use as claim evidence in current revision:** $D2$, $M14$, $\mathrm{PLR}$ if all-NaN in run outputs.

---

## Equations appendix (for manuscript)

### Encounter safety thresholds (M3)

Define the encounter index set:
$$
\mathcal{E}=\{(i,j,t)\mid i<j,\; d_{ij}(t)\le d_{\mathrm{enc}}\}.
$$

Define safe-encounter subset:
$$
\mathcal{S}=\{(i,j,t)\in\mathcal{E}\mid d_{ij}(t)\ge d_{\mathrm{safe}}\}.
$$

Then:
$$
\mathrm{ESR}=\frac{|\mathcal{S}|}{|\mathcal{E}|},
\quad
\mathrm{ESR}=1\;\text{if}\;|\mathcal{E}|=0.
$$

### Online COLREG encounter trigger

For agents $i,j$ with positions $p_i=(r_i,c_i)$, $p_j=(r_j,c_j)$:
$$
d^{(2)}_{ij}(t)=\sqrt{(r_i-r_j)^2+(c_i-c_j)^2}.
$$

With per-agent encounter radii $\rho_i,\rho_j$:
$$
R^{\mathrm{colreg}}_{ij}=\max(\rho_i,\rho_j),
\qquad
\text{inside encounter region}\iff d^{(2)}_{ij}(t)\le R^{\mathrm{colreg}}_{ij}.
$$

### SA* heuristic tie-break

The planner uses Chebyshev distance with an infinitesimal Euclidean tie-break:
$$
h(n)=h_{\infty}(n)+\epsilon_{\mathrm{tie}}\,h_2(n),
$$
$$
h_{\infty}(n)=\max\left(|\Delta r|,|\Delta c|\right),\qquad
h_2(n)=\sqrt{(\Delta r)^2+(\Delta c)^2},
$$
with $\epsilon_{\mathrm{tie}}=10^{-4}$ in the current implementation.

This preserves primary Chebyshev ordering while deterministically preferring geometrically closer nodes when $h_{\infty}$ ties.

---

## Note about Chebyshev distance used in PE \cite{dai2025path}:
In grid-world environments,
the Chebyshev distance is often preferable to Euclidean or Manhattan distance 
when agents are allowed to move in both cardinal and diagonal directions 
with uniform movement cost. 
Unlike the Manhattan metric, 
which assumes movement only along horizontal and vertical axes, 
the Chebyshev distance captures the minimum number of discrete grid steps required 
when diagonal traversal is permitted, 
thereby providing a more realistic approximation of optimal path cost 
in 8-connected environments. 
Compared with Euclidean distance, 
Chebyshev distance better reflects the discrete nature of grid navigation 
because it operates directly on lattice-based movement constraints 
rather than continuous geometric space. 
Furthermore, 
its computational simplicity, relying only on the maximum coordinate difference 
rather than square-root operations, makes it efficient for large-scale simulations 
and multi-agent systems. 
Consequently, 
Chebyshev distance provides a suitable balance between computational efficiency 
and movement realism for evaluating traversal optimality, path tortuosity, 
and navigation efficiency in discrete grid-world scenarios.
