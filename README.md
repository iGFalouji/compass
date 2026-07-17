# Collaborative Perception for Decentralised Navigation in Heterogeneous Maritime Fleets
#### Experiments for paper submitted to ACSOS 2026.

#### Authors

**Ghassan Al-Falouji** (gaf@informatik.uni-kiel.de)
**Sven Tomforde** (st@informatik.uni-kiel.de)

Department of Computer Science, Kiel University, Germany

**Martina Baiardi** (m.baiardi@unibo.it)
**Danilo Pianini** (danilo.pianini@unibo.it)

Department of Computer Science and Engineering, University of Bologna, Italy

**Elsy Kaddoum** (elsy.kaddoum@irit.fr)

IRIT, University of Toulouse, France

### Abstract

Autonomous maritime navigation is characterised by high fleet density, dynamic conditions, and strong vessel
heterogeneity, posing major challenges to decentralised coordination and safe navigation. 
We investigate how sharing situational awareness between vessels influences navigation performance,
comparing two decentralised communication strategies (self-state broadcasting and bounded-gossip) against a centralised Conflict-Based Search (CBS) planner, and evaluate four perception aggregation policies across four fleet archetypes, three fleet sizes, and varying communication noise levels over 9,000 simulation runs. 
Four key findings emerge: 
1. decentralised Space-Time A*-based planners consistently outperform CBS, which collapses to 36.3% navigation success at scale versus 85.4% for broadcasting; 
2. richer shared belief maps improve situational awareness but inflate deadlock rates: improved perception does not automatically improve navigation success unless co-designed with coordination; 
3. reputation-based aggregation provides the highest map accuracy under noise by discounting less-trusted intermediaries; 
4. even 20% non-communicating (EMCON) vessels measurably degrade collective coverage with limited impact on individual mission success

## Requirements 
- Python 3.10

## 1. Install

```bash
# From the compass repo root
python3.10 -m venv venv
source venv/bin/activate
bash setup_venv.sh          # Poetry venv + kernel registration + import check
poetry shell                # activate the venv
poetry install              # re-install after dependency changes
```

`setup_venv.sh` installs four dependency groups:

| Group      | Purpose                                                       |
|------------|---------------------------------------------------------------|
| main       | Simulator runtime (pettingzoo, torch, cbs-mapf, …).           |
| `dev`      | pytest, ruff, black, coverage.                                |
| `analysis` | tslearn, similaritymeasures, hmmlearn (offline trajectory cmp). |
| `notebook` | jupyterlab, ipykernel, ipywidgets, nbclient (playground).     |

It also registers a Jupyter kernel called **`compass`** (display name
*Python (compass)*) so `playground/results_check.ipynb` can run
against the project venv out of the box.

If you only need the runtime (no dev / notebook):

```bash
poetry install --only main
```

All dependencies are pinned in `pyproject.toml` / `poetry.lock`.

## 2. Running at a glance

Four entry points are shipped:

| Command                                 | Purpose                                         |
|-----------------------------------------|-------------------------------------------------|
| `python -m runner.experiment`           | Full factorial / filtered experiment.           |
| `python -m runner.scalability`          | M17 scalability sweep (§7.6).                   |
| `python -m runner.recompute_metrics`    | Offline metric recompute from pickled episodes. |
| `poetry run jupyter lab`                | Open `playground/results_check.ipynb` for replay + similarity. |

Smoke test (three conditions, one seed, no video):

```bash
poetry run python -m runner.experiment \
    --only E1_S1 --seed 0 --n 10 --sigma 0 \
    --no-render --max-episodes 3 \
    --output results/ --subdir smoke
```

Full factorial run:

```bash
poetry run python -m runner.experiment \
    --output results/ --subdir experiments \
    --runner-matrix configs/runner_matrix.yaml \
    -j 32
```

On startup the runner prints the exact `tail -F` / `watch` command for
the live dashboard; see [§6](#6-live-progress-tracking).

Scalability sweep (M17 only):

```bash
poetry run python -m runner.scalability --output results/ --subdir experiments
```

## 3. Configuration files

| File                                  | Role                                                                                            |
|---------------------------------------|-------------------------------------------------------------------------------------------------|
| `configs/experiment.yaml`             | **Source-of-truth simulation config**: archetypes, scenarios, trust, communication, oracle, runner defaults. |
| `configs/runner_matrix.yaml`          | Thin **runner-level overrides** (CPU budget, output subdir, render flag) + selection presets. Consumed via `--runner-matrix`. |
| `configs/section_6-outline_2-experiments_design.csv`   | Canonical experiment × scenario × variable map (spec input for the paper).         |
| `configs/section_6-outline_2-experiments_variables.csv`| Canonical variable level definitions (V0..V6).                                      |

`experiment.yaml` never needs to be edited for host-specific
overrides — put those in `runner_matrix.yaml` and pass
`--runner-matrix configs/runner_matrix.yaml`.

### Key YAML blocks

```yaml
# configs/experiment.yaml — excerpt
oracle:
  timeout_s: 300.0         # CBS wall-clock cap (§6.5 — 300 s)

runner:
  cpu_percent: 1.0         # fraction of os.cpu_count() used by default
  n_workers:               # absolute override (wins over cpu_percent)
  n_workers_cap: 64        # hard ceiling (protects shared hosts)
  output_dir: results      # default root (overridden by --output)
  subdir: experiments      # default top-level group (overridden by --subdir)
  render: true             # default render flag (overridden by --render / --no-render)

archetypes:                # A1 high-cap | A5 legacy | A7 EMCON
  A1: { fov_deg: 120, dov_cells: 7, cr_cells: 10, mc_steps: 200, comms: true,  encounter_radius_cells: 3, colour: "#1f77b4", polygon: triangle }
  A5: { fov_deg:  45, dov_cells: 4, cr_cells:  5, mc_steps:  20, comms: true,  encounter_radius_cells: 3, colour: "#ff7f0e", polygon: square   }
  A7: { fov_deg:  90, dov_cells: 4, cr_cells:  0, mc_steps: 200, comms: false, encounter_radius_cells: 3, colour: "#2ca02c", polygon: diamond  }

experiment:
  seeds_per_condition: 25
  fleet_sizes: [10, 30, 60]
  aggregation_modes:        # defaults; Regime B also uses REPUTATION
    regime_a: [SELF, UMEAN, TRUST]
    regime_b: [SELF, UMEAN, TRUST, REPUTATION]
  ttl_payloads:
    regime_a: [1]
    regime_b: [1, 5]
  experiments:              # E× ↔ (scenario, regime), σ matrix, CBS baseline
    # sigmas.assignment: sample (per-agent U(0,σ)) or fixed (all agents = σ)
    E1: { sigmas: { assignment: sample, values: [0, 1, 2, 5] }, ... }
    E2: { sigmas: { assignment: fixed, values: [2.0] }, ... }
    # … E3–E5 — see configs/experiment.yaml
```

Worker-count precedence (highest first):

1. CLI `--n-workers / -j`.
2. `runner.n_workers` in YAML (or `runner_matrix.yaml`).
3. `runner.cpu_percent * os.cpu_count()`.
4. Default: all cores.

`runner.n_workers_cap` is applied after 2/3 to clamp the result. The
effective worker count is printed at startup.

## 4. CLI reference — `runner.experiment`

| Flag                                 | Meaning                                                                 |
|--------------------------------------|-------------------------------------------------------------------------|
| `--config PATH`                      | Simulation YAML (default `configs/experiment.yaml`).                    |
| `--runner-matrix PATH`               | Runner-override YAML (default none).                                    |
| `--output PATH`                      | Root results directory (overrides `runner.output_dir`).                 |
| `--subdir NAME`                      | Top-level grouping (overrides `runner.subdir`).                         |
| `--only FILTER`                      | Filter experiments/scenarios (see **--only Filter formats** below).     |
| `--seed N`                           | Filter: single seed index.                                              |
| `--n N`                              | Filter: fleet size (must be one of `fleet_sizes`).                      |
| `--sigma F`                          | Filter: sensor noise σ (must match a level in that experiment’s `sigmas` in YAML). |
| `--render` / `--no-render`           | Force MP4 rendering on/off (overrides YAML).                            |
| `--max-episodes N`                   | Stop after N episodes (debug / smoke).                                  |
| `-j`, `--n-workers N`                | Worker count (highest precedence).                                      |
| `--dry-run`                          | Print the episode tags that would be executed.                          |
| `--log-level LEVEL`                  | Python logging level (default INFO).                                    |
| `--progress` / `--no-progress`       | Attach / detach the live progress dashboard (default: **on**).          |
| `--progress-refresh F`               | Seconds between `progress.txt` snapshots (default: 2.0).                |
| `--progress-stdout-every F`          | Seconds between stdout echoes of the dashboard; `0` disables (default: 60). |

### `--only` Filter formats

The `--only` flag supports flexible filtering of experiments and scenarios:

| Format                       | Example                    | Effect                                               |
|------------------------------|----------------------------|------------------------------------------------------|
| Single experiment            | `--only E1`                | All scenarios in E1 (Baseline, S1, S2)               |
| Multiple experiments         | `--only E1,E5`             | All scenarios in E1 and E5                           |
| Specific scenario            | `--only E1_S2`             | Only S2 in E1                                        |
| Baseline scenario            | `--only E1_BASELINE`       | Only Baseline in E1                                  |
| Mixed format                 | `--only E1_S2,E3_S5,E5`    | E1 S2, E3 S5, and all E5 scenarios                   |
| Complex mix                  | `--only E1_BASELINE,E1_S2,E5_BASELINE,E5_S9` | Specific scenarios from multiple experiments |

**Common use cases:**

```bash
# Re-run all scenarios in E1 and E5 (e.g., after incomplete run)
python -m runner.experiment --only E1,E5 -j 12 --render

# Run only specific scenarios that failed
python -m runner.experiment --only E1_S2,E5_BASELINE -j 10 --render

# Test a single scenario on one seed
python -m runner.experiment --only E1_S1 --seed 0 --n 10 --sigma 0 --no-render
```

### Filter semantics

The filters stack and they derive the progress-dashboard axes from the
resulting spec list — nothing is hardcoded. For example:

```bash
# Compare the three aggregation modes of Regime A on one seed, one N, no noise.
python -m runner.experiment --only E1_S1 --seed 0 --n 10 --sigma 0 --no-render
```

runs exactly 3 episodes (SELF / UMEAN / TRUST) and the dashboard
shows a 3-cell bar, one "active seed-bucket" of size 3, and three
lines under "Running now".

```bash
# All 25 seeds of one bucket.
python -m runner.experiment --only E1_S1 --n 10 --sigma 0 --no-render
```

runs 3 × 25 = 75 episodes and the dashboard fills the 25-seed bucket
progressively as replicates finish.

```bash
# Re-run all E1 and E5 scenarios (e.g., after incomplete run).
python -m runner.experiment --only E1,E5 -j 12 --render
```

runs all scenarios from E1 (Baseline, S1, S2) and E5 (Baseline, S9),
including all seeds, fleet sizes, sigma levels, and modes defined in the config.

## 5. Output layout

```text
results/
  <subdir>/                          experiments | smoke | test_units
    YYYYMMDD-HHMMSS/                 one timestamped run
      progress.txt                   live + final hierarchical dashboard
      episodes.jsonl                 flat per-episode summary
      metrics.parquet                aggregated metrics for the run (ALL episodes)
      figures/                       Figs 1–6 (auto-generated, §7)
      stats/                         summary.csv / summary.tex (bootstrap CI, §7)
      Ex_Sy_seedzzz/                 e.g. E1_S1_seed007
        N{N:02d}_sigma{s}_mode{M}_ttl{t}/   # One folder per condition
          metrics/
            metrics.parquet          single-row per-episode metrics
            episode_result.pkl       serialised EpisodeResult (offline recompute)
          videos/
            episode.mp4              only when render=True
            trail_final.png          matplotlib trail + termination overlay
          tensorboard/
            events.out.tfevents.*
          logs/
            episode.log              per-step JSON Lines (belief/trust/RP)
            encounters.log           per-COLREG-event JSON Lines
            trajectory.npz           (cached; auto-generated on first replay load)
```

CBS conditions use `modeCBS` and `ttlNA`, e.g. `N50_sigma1_modeCBS_ttlNA`.

`runner.output_dir` in YAML is a fallback for programmatic callers —
the CLI always takes precedence when `--output` is passed.

### Understanding the data files

| File | Content | Size | Use case |
|------|---------|------|----------|
| **Run-level files** (one per YYYYMMDD-HHMMSS run) ||||
| `metrics.parquet` | Concatenated metrics from ALL episodes (one row per episode) | ~1-10 MB | Statistical analysis, aggregated plots, NQG computation |
| `episodes.jsonl` | Flat JSON Lines summary (spec + metrics + status) | ~1-5 MB | Quick grep/jq queries, debugging |
| `progress.txt` | Final dashboard snapshot | ~10 KB | Verify completion status |
| `figures/` | Auto-generated paper plots (PDF + PNG) | ~1-5 MB | Publication figures |
| `stats/` | Bootstrap CI, summary tables (CSV, LaTeX) | ~100 KB | Statistical reporting |
| **Condition-level files** (one per episode = seed × N × σ × mode × ttl) ||||
| `metrics/metrics.parquet` | Single-row per-episode metrics (M1-M17) | ~10 KB | Individual episode inspection |
| `metrics/episode_result.pkl` | Pickled `EpisodeResult` (spec, grid, starts, goals, final belief/trust/rep) | ~50-200 KB | Offline metric recomputation, replay |
| `logs/episode.log` | Per-step JSON Lines (positions, headings, beliefs, trust, messages, planner times) | ~1-10 MB | Time-series analysis, replay, trajectory reconstruction |
| `logs/encounters.log` | Per-COLREG-event JSON Lines (type, participants, resolution) | ~10-100 KB | Conflict analysis |
| `logs/trajectory.npz` | Cached numpy arrays (auto-generated by `analysis.replay`) | ~500 KB | Fast replay loading |
| `videos/episode.mp4` | Rendered video (if `--render` enabled) | ~5-50 MB | Visual inspection |
| `videos/trail_final.png` | Final trajectory overlay | ~500 KB | Static trajectory visualization |

## 6. Live progress tracking

Running 9 000 episodes is quiet by default, which is terrible under
tmux. COMPASS ships a thread-safe progress tracker that writes three
channels simultaneously (enabled by default; opt out with
`--no-progress`):

- **tqdm bar on stderr** (auto-disables when stderr is not a TTY, so
  pipes to `tee`/log files stay clean):
  ```
  episodes: 60%|███▌    | 18/30 [00:06<00:04, 2.99ep/s, ok=18 fail=0 run=4]
  ```

- **Atomic file `<run_root>/progress.txt`** refreshed every
  `--progress-refresh` seconds (default 2 s). This is the one you read
  from another tmux pane with `tail -F` or `watch`.

- **Periodic stdout dashboard** every `--progress-stdout-every`
  seconds (default 60 s) for the pane the runner is printing into.
  Set to `0` to disable.

All three share the same hierarchical view:

1. **Overall** — bar, `done / fail / run / pend`, rate (ep/s), ETA.
2. **By experiment** — one bar per `E1`/`E2`/…
3. **By scenario** — one bar per `E1_S1`, `E1_S2`, … (includes CBS baselines).
4. **Active seed-buckets** — one bar per
   `(experiment, scenario, N, σ, mode, ttl)`, with `18✓ 0✗ 4⟳ / 25`
   showing exactly the 25-seed replication granularity. Bucket size
   comes from the filtered spec list, never from a hardcoded constant.
5. **Running now** — every live episode with per-episode wall-clock elapsed.
6. **Recent failures** — tag + exception repr (last 10).

Example mid-run snapshot:

```text
COMPASS progress [LIVE] — results/experiments/20260424-120000
updated=2026-04-24 12:53:20  elapsed=6s  eta=4s  rate=2.99 ep/s
Overall    [██████████████··········]  60.0%  done=18/30  fail=0  run=4  pend=8

By experiment:
  E1    [██████████████··········]  60.0%  done=18/30  fail=0  run=4

By scenario:
  E1_S1                   [██████████████··········]  60.0%  done=18/30  fail=0  run=4

Active seed-buckets (showing top 1 of 1; each bucket = 25 seeds):
  E1_S1  N10 σ=0 mode=SELF ttl=1                    [███████████····]  72.0%   18✓  0✗  4⟳ / 25

Running now (4):
  E1_S1_seed018_N10_sigma0_modeSELF_ttl1                                      0s
  ...
```

The tracker survives SIGINT: the current state is flushed to
`progress.txt` before the runner exits, and the file's final header
switches to `[FINAL]`.

## 7. Running long experiments on a remote host (tmux)

```bash
# First SSH login
tmux new -s compass_20260424 -d                 # new detached session
tmux send-keys -t compass_20260424 "poetry run python -m runner.experiment \
    --output results/ --subdir experiments \
    --runner-matrix configs/runner_matrix.yaml \
    -j 32" Enter

# Watch progress from another pane / another ssh session
tail -F results/experiments/$(ls -1t results/experiments | head -1)/progress.txt

# Reattach
tmux attach -t compass_20260424
# Ctrl-b d to detach; tmux ls to list; tmux kill-session -t <name> to stop.
```

See [`TMUX_CHEATSHEET.md`](TMUX_CHEATSHEET.md) for more recipes
(detached launch, peek without attaching, kill-session, etc.).

## 8. Offline metric recomputation

If you change a metric definition in `src/metrics/` you do **not**
need to rerun the simulator. Every episode snapshots its full
`EpisodeResult` into `metrics/episode_result.pkl`, and:

```bash
# Whole run
python -m runner.recompute_metrics \
    --run-root results/experiments/20260423-165000

# Single episode
python -m runner.recompute_metrics \
    --episode-dir results/experiments/20260423-165000/E1_S1_seed000/N10_sigma0_modeUMEAN_ttl5
```

Each invocation re-runs `metrics.aggregator.compute_all_metrics(result)`
and overwrites `metrics/metrics.parquet` in place. The top-level
`metrics.parquet` is reassembled by re-concatenating the per-condition
files (see `runner.logger.ExperimentLogger`).

## 9. TensorBoard

```bash
tensorboard --logdir results/<subdir>/YYYYMMDD-HHMMSS/ --port 6006
```

Emitted scalar tags:

- `nav/n_active`, `nav/n_success`
- `planner/sa_step_time_mean`  (M17 decentralised step-time mean)
- `planner/colreg_events_step`
- `comm/cum_messages`

## 10. Offline replay & trajectory similarity (notebook)

The `analysis.replay` and `analysis.similarity` packages load finished
episodes without rerunning the simulator, reconstruct the scenario
(grid + obstacles + starts + goals + archetypes), and compute
spatio-temporal similarity across conditions for the same seed.

### Starting the notebook

```bash
poetry run jupyter lab      # select kernel "Python (compass)"
```

Open `playground/results_check.ipynb`. The sections of the notebook:

| §  | Purpose                                                                                     |
|----|---------------------------------------------------------------------------------------------|
| 1  | Paths / project-root discovery.                                                             |
| 2  | `load_group()` — pull a seed's episodes across aggregation modes into one dict of bundles.  |
| 3  | Reconstruct scenario from seed, validate the map is identical across modes.                 |
| 4  | Overlay trajectories on the map, draw starts/goals, and mark encounter events.              |
| 5  | Bitwise path-identity table (is SELF path ≡ TRUST path ≡ UMEAN path?).                       |
| 6  | Pairwise similarity matrices across methods (DTW, LCSS, Fréchet, Hausdorff, ST-match, HMM). |
| 7  | Internal-state plots (TM, cumulative messages) that diverge even when paths are identical. |
| 8  | Grounded answers to the "why are paths identical?" question (regime, σ, archetype).         |
| 9  | Ablation sweep: DTW similarity to SELF baseline across (N, scenario, σ, mode, ttl).         |

### Programmatic API

```python
from pathlib import Path
from analysis.replay import load_group, reconstruct_scenario
from analysis.similarity import similarity_matrix

run_root = Path("results/experiments/20260423-163338")

bundles = load_group(
    run_root=run_root,
    experiment="E4", scenario="S7", seed_index=20,
    fleet_size=5, sigma=0.0, ttl=1,
    modes=["SELF", "UMEAN", "TRUST"],
)

scene = reconstruct_scenario(bundles["SELF"].spec, cfg)   # deterministic from seed

mat = similarity_matrix(
    {mode: b.trajectory for mode, b in bundles.items()},
    method="dtw",
)
```

Supported similarity methods: `euclidean_mean`, `dtw`, `lcss`, `edr`,
`frechet`, `hausdorff`, `st_match`, `heading`, `speed`, `hmm`
(optional — needs `hmmlearn`). Each returns a raw distance and a
`[0, 1]` normalised similarity so they can be plotted on the same heat-map.

Trajectory bundles are cached to `.npz` via `Trajectory.to_npz` /
`Trajectory.from_npz` — useful when iterating on a metric without
re-parsing `episode.log`.

## 11. Post-simulation data analysis workflow

After experiments complete, you have multiple analysis pathways
depending on your goal: aggregated statistics, individual episode
inspection, or trajectory-level comparison.

### Quick start: Analyze aggregated metrics

The **fastest** path to results uses the run-level `metrics.parquet`:

```bash
# 1. Locate your run directory
RUN_DIR=results/experiments/20260424-180014

# 2. Run statistical analysis + generate figures
python src/run_analysis.py --parquet $RUN_DIR/metrics.parquet \
                           --figures-dir $RUN_DIR/figures

# Or run statistics only
python src/run_analysis.py --parquet $RUN_DIR/metrics.parquet --stats-only

# Or figures only
python src/run_analysis.py --parquet $RUN_DIR/metrics.parquet --figures-only
```

This reads the concatenated metrics for **all episodes** and computes:
- Kruskal-Wallis H-test across aggregation modes (SELF, UMEAN, TRUST, REPUTATION)
- Dunn post-hoc pairwise comparisons (if H-test significant)
- Bootstrap 95% BCa confidence intervals for key metrics
- Paper figures (Figs 1–6) in PDF and PNG formats

**Output**: `figures/` directory with publication-ready plots + console statistical summary.

### Inspect individual episode observations

To examine **step-by-step agent observations** for a specific episode:

```bash
# 1. Navigate to a condition directory
cd results/experiments/20260424-180014/E1_S2_seed007/N10_sigma0_modeSELF_ttl1/

# 2. Examine the per-step log (JSON Lines format)
head -20 logs/episode.log
jq '.step,.agents' logs/episode.log | head -50

# 3. Load in Python for detailed analysis
```

```python
import json
from pathlib import Path

# Parse episode.log
log_path = Path("results/experiments/.../logs/episode.log")
steps = [json.loads(line) for line in log_path.read_text().splitlines()]

# Each step contains:
#   - step: int
#   - agents: dict[agent_id, {pos, heading, status, planner_u_star, action,
#                              TM (trust matrix), RM (reputation), BM (belief),
#                              planner_step_time_s, colreg_fired, ...}]
#   - cum_messages: int
#   - n_conflicts: int

# Example: Extract agent 0's positions over time
positions = [step["agents"]["0"]["pos"] for step in steps if "0" in step.get("agents", {})]
print(f"Agent 0 trajectory: {positions}")

# Example: Extract trust matrix at step 50
step_50 = next(s for s in steps if s["step"] == 50)
agent_0_trust = step_50["agents"]["0"]["TM"]  # dict of {other_agent_id: trust_value}
print(f"Agent 0's trust at step 50: {agent_0_trust}")
```

**Available in `episode.log` per agent per step**:
- `pos`: `[row, col]` grid position
- `heading`: `"N"` | `"NE"` | `"E"` | ... (8 cardinal directions)
- `status`: `"active"` | `"success"` | `"timeout"` | `"collision"`
- `planner_u_star`: planned action before COLREG
- `action`: actual action after COLREG resolution
- `TM`: trust matrix (dict: `{agent_id: float}`, self excluded)
- `RM`: reputation matrix (if Regime B with REPUTATION mode)
- `BM`: belief matrix (fused observations from neighbors)
- `planner_step_time_s`: M17 planning latency for this agent this step
- `colreg_fired`: boolean, did COLREG override the planner this step

### Load episode bundle for replay and trajectory analysis

Use `analysis.replay` to load **complete episode bundles** with typed
numpy arrays (faster than parsing JSON logs every time):

```python
from pathlib import Path
from analysis.replay import load_episode, load_group, reconstruct_scenario
from utils.config import load_config

# Load a single episode
condition_dir = Path("results/experiments/20260424-180014/"
                     "E1_S2_seed007/N10_sigma0_modeSELF_ttl1")
bundle = load_episode(condition_dir)

# Access typed trajectory data
print(f"Agent IDs: {bundle.trajectory.agent_ids}")
print(f"Positions shape: {bundle.trajectory.positions.shape}")  # (n_agents, n_steps, 2)
print(f"Trust matrix shape: {bundle.trajectory.trust.shape}")   # (n_agents, n_agents, n_steps)

# Load multiple modes for the same seed (for comparison)
cfg = load_config("configs/experiment.yaml")
group = load_group(
    run_root=Path("results/experiments/20260424-180014"),
    experiment="E1",
    scenario="S2",
    seed_index=7,
    fleet_size=10,
    sigma=0.0,
    ttl_payload=1,
    modes=["SELF", "UMEAN", "TRUST"],
)

# group is dict: {"SELF": bundle, "UMEAN": bundle, "TRUST": bundle}
for mode, bundle in group.items():
    print(f"{mode}: {bundle.n_steps} steps, {bundle.n_success} success")

# Reconstruct the scenario (grid + obstacles + starts + goals)
scene = reconstruct_scenario(group["SELF"].spec, cfg)
print(f"Grid size: {scene.rows}×{scene.cols}, obstacles: {scene.grid.sum()}")
```

**EpisodeBundle attributes**:
- `spec`: `EpisodeSpec` (experiment, scenario, seed, N, σ, mode, ttl)
- `metrics`: single-row pandas DataFrame with M1-M17 metrics
- `trajectory`: `Trajectory` object with typed numpy arrays:
  - `agent_ids`: `(n_agents,)`
  - `steps`: `(n_steps,)`
  - `positions`: `(n_agents, n_steps, 2)` — grid `[row, col]`
  - `headings`: `(n_agents, n_steps)` — direction codes (0-7)
  - `statuses`: `(n_agents, n_steps)` — status codes
  - `planned`: `(n_agents, n_steps)` — planner actions
  - `resolved`: `(n_agents, n_steps)` — actual actions
  - `trust`: `(n_agents, n_agents, n_steps)` or `None`
  - `reputation`: `(n_agents, n_agents, n_steps)` or `None`
  - `planner_times_s`: `(n_agents, n_steps)` — M17 per-agent per-step
- `encounters`: list of `EncounterEvent` (COLREG conflicts)
- `n_steps`, `n_success`, `n_timeout`, `n_collision`: summary ints

### Compare trajectories across aggregation modes

```python
from analysis.similarity import similarity_matrix

# Compute pairwise trajectory similarity (DTW)
mat = similarity_matrix(
    {mode: b.trajectory for mode, b in group.items()},
    method="dtw",
)
print(mat)  # pandas DataFrame with mode names as index/columns
```

**Supported similarity methods**:
- `dtw`: Dynamic Time Warping
- `lcss`: Longest Common Subsequence
- `frechet`: Fréchet distance
- `hausdorff`: Hausdorff distance
- `euclidean_mean`: mean Euclidean distance per step
- `edr`: Edit Distance on Real sequences
- `st_match`: Spatio-Temporal Match
- `hmm`: Hidden Markov Model alignment (requires `hmmlearn`)

### Aggregate metrics across multiple runs or experiments

If you ran experiments at different times or want to combine E1 and E5:

```python
import pandas as pd
from pathlib import Path

# Concatenate metrics from multiple runs
run1 = pd.read_parquet("results/experiments/20260424-180014/metrics.parquet")
run2 = pd.read_parquet("results/experiments/20260425-120000/metrics.parquet")
combined = pd.concat([run1, run2], ignore_index=True)

# Filter to E1 and E5 only
e1_e5 = combined[combined["experiment"].isin(["E1", "E5"])]

# Compute Navigation Quality Gap (NQG = M2_PE for decentralized - CBS)
cbs_baseline = e1_e5[e1_e5["aggregation"] == "CBS"].groupby(["seed", "fleet_size", "sigma"])["M2_PE_mean"].mean()
decentralized = e1_e5[e1_e5["aggregation"] != "CBS"]
# ... (merge on seed/N/sigma, compute delta)

# Export for external tools
combined.to_csv("combined_metrics.csv", index=False)
combined.to_excel("combined_metrics.xlsx", index=False)
```

### Re-run metrics after changing metric definitions

If you modify a metric in `src/metrics/`, recompute without re-simulating:

```bash
# Whole run
python -m runner.recompute_metrics \
    --run-root results/experiments/20260424-180014

# Single episode
python -m runner.recompute_metrics \
    --episode-dir results/experiments/20260424-180014/E1_S2_seed007/N10_sigma0_modeSELF_ttl1
```

This re-runs `metrics.compute_all_metrics()` using the pickled
`episode_result.pkl` and overwrites `metrics/metrics.parquet`. The
run-level `metrics.parquet` is then re-concatenated by the logger.

### Workflow summary

```
┌─────────────────────────────────────────────────────────────────┐
│ After simulation completes                                      │
└─────────────────────────────────────────────────────────────────┘
                          │
                          ▼
         ┌────────────────┴────────────────┐
         │                                 │
         ▼                                 ▼
┌────────────────────┐          ┌────────────────────────┐
│ Aggregated stats   │          │ Individual inspection  │
│ (all episodes)     │          │ (single episode)       │
└────────────────────┘          └────────────────────────┘
         │                                 │
         ▼                                 ▼
  python src/run_analysis.py        jq/Python parse
  --parquet RUN/metrics.parquet     logs/episode.log
         │                                 │
         ▼                                 ▼
  - Kruskal-Wallis test          - Step-by-step observations
  - Bootstrap CI                 - Trust/belief matrices
  - Paper figures (PDF+PNG)      - Planner times (M17)
  - stats/ output                - COLREG events
                                          │
                          ┌───────────────┴───────────────┐
                          │                               │
                          ▼                               ▼
                ┌──────────────────┐          ┌─────────────────────┐
                │ Replay bundle    │          │ Trajectory analysis │
                │ (load_episode)   │          │ (load_group)        │
                └──────────────────┘          └─────────────────────┘
                          │                               │
                          ▼                               ▼
                  - Typed numpy arrays          - Compare SELF/UMEAN/TRUST
                  - Reconstruct scenario        - DTW/LCSS/Fréchet similarity
                  - Visualize trajectories      - Identify path divergence
                  - Export to other tools       - Ablation analysis
```

## 12. Testing

```bash
poetry run pytest tests/ -q                           # full unit + integration suite
poetry run pytest tests/test_regimes_integration.py   # cross-cutting only
poetry run pytest tests/analysis                      # offline replay + similarity
```

The suite covers M17 planning-latency, SA*, CBS oracle wrapper, trust,
fusion, COLREG rules, episode determinism, paths, metrics, the
regime-level integration invariants, the offline replay loader, and
the similarity primitives (identity / symmetry / monotonicity under
translation).

## 13. Conflict resolution (COLREG)

Full COLREG 1972 Rules 13 / 14 / 15 are implemented as a post-filter
over SA* intents:

1. SA* proposes one-step actions for every active agent.
2. Pairs that either (a) target the same cell or (b) lie inside each
   other's encounter region are considered in conflict.
3. Give-way agent per pair is chosen by rule geometry:
   - Rule 13 (overtaking) — astern vessel is give-way.
   - Rule 14 (head-on)    — both turn to starboard (alphabetical
     tie-break by `agent_id`).
   - Rule 15 (crossing)   — vessel with the other on its starboard is
     give-way.
   - Fallback — lower `agent_id` yields.
4. Give-way vessel attempts the cascade:
   `starboard 90° → starboard 45° → port 45° → stay`.
5. Any deviation from the SA* intent is logged to `encounters.log`.

CBS plans are conflict-free by construction and therefore skip COLREG.

### How to read COLREG overlays in videos

Two different circular overlays are shown and they have different roles:

- **Encounter region (filled archetype colour)**:
  - Radius = `agent.archetype.encounter_radius_cells` from
    `configs/experiment.yaml` (default `3` cells).
  - Used by COLREG logic for proactive conflict detection: if two
    agents are within the pairwise radius (`max(r_i, r_j)`), the pair
    is considered in conflict even before a same-cell next-step
    collision.
- **Conflict highlight (small orange circle + orange link line)**:
  - Visual emphasis only for pairs detected as conflicting in the
    current step.
  - Rendered with a fixed display radius (~`1.6` cells in pixel
    space) to keep conflict markers readable in dense scenes.
  - Does **not** set COLREG distances and does not change planner
    behaviour by itself.

Tie-breaking details:

- Fallback tie-break rule is by lower `agent_id` yielding.
- Rule 14 (head-on) marks both vessels as give-way and both apply the
  starboard-first cascade.
- Numeric radii (e.g. `2` vs `3`) are **not** used directly as
  tie-break keys; the configured encounter radius only controls when
  a pair enters COLREG conflict handling.

`safety.d_enc_cells` / `safety.d_safe_cells` are currently config
fields for safety reporting/compatibility and are not the radius
source for COLREG resolution in the current implementation.

## 14. Video render legend

The MP4 renderer (`videos/episode.mp4`) is an annotated diagnostic
view, not just a trajectory replay. The elements below are drawn
every step:

- **Ship icon (filled polygon)**: active agent at current cell,
  archetype-coded colour (`A1/A5/A7` from the YAML `colour` field).
- **ID label on ship**: numeric `agent_id`.
- **FoV cone (transparent wedge)**: sensing cone using `fov_deg` and
  `dov_cells`.
- **Comms ring (dashed circle)**: communication range using `cr_cells`
  (drawn only when `comms=true` and `cr_cells > 0`).
- **Encounter region (filled disk)**: COLREG encounter radius from
  `encounter_radius_cells`.
- **Conflict highlight (orange circle + orange line)**: renderer
  marker for pairs flagged as conflicting this step. Visual-only.
- **Communication arc (curved line from sender to receiver)**:
  - Appears when a message was received in this step (`receiver.inbox`).
  - Arc colour follows the **sender** archetype colour.
  - Arrowhead points to the receiver.
  - Animated expanding rings at sender indicate radio transmission.
- **Goal flag**: per-agent goal cell in archetype colour, with label
  `ID(archetype)`.
- **Trail polyline**: full historical path of each agent in its colour.
- **Life bar under agent**:
  - Active: time/stall progression (green→yellow→orange/red).
  - Success: full green. Crash/stuck terminal: full red.
- **Inactive status symbol**:
  - Crash: explosion marker.
  - Stuck: amber badge + anchor icon.
  - Success: green badge with check mark.
- **HUD (top-left)**: step/horizon, regime, aggregation mode,
  scenario, `N`, `sigma`, and cumulative messages.
- **Legend (bottom-left)**: archetype colour mapping.

Communication arcs represent *message delivery events in that step*,
not physical links that persist across time.

### Final aggregated trail image (`trail_final.png`)

Static matplotlib summary generated at episode end, intended for
quick post-hoc inspection of path outcomes:

- **Background**: obstacle map (dark squares).
- **Per-agent line**: full trajectory from start to terminal step.
- **Start marker**: triangle (`^`) at first position.
- **Goal marker**: star (`*`) at assigned goal.
- **Legend entry**: `A<id> (<status>)`, where status is final
  (`success`, `crash`, `stuck`, …).
- **Title**: episode tag + total executed steps.

Compared with the MP4, `trail_final.png` does **not** show step-wise
overlays (FoV / comms arcs / conflict circles / life bars). It is a
condensed endpoint view of "who went where and how they finished".

## 15. CBS oracle

- Runs `cbs-mapf` per episode.
- Wall-clock budget: `cfg.oracle.timeout_s` (default **300 s**).
- Noisy oracle perturbs only **dynamic agent starting positions**;
  the static sea-chart (obstacles) is assumed known exactly by the
  control room — there is no `p_add` / `p_rem` map corruption in the
  current design (an earlier §5.2 draft has been retired).
- Timeouts are logged with the offending agent set and produce
  `PL_CBS = cfg.oracle.timeout_s` as a metric sentinel; such episodes
  are excluded from PLR / NQG.
- The wrapper uses `concurrent.futures.ThreadPoolExecutor` for its
  portable cap plus best-effort `SIGALRM` on POSIX main threads.
  Under `multiprocessing.Pool`, each worker is its own main thread,
  so the signal path is safe.

## 16. Per-metric module layout

All metrics live in `src/metrics/`, one file per paper metric:

```text
src/metrics/
  m1_nsr.py     — Navigation Success Rate
  m2_pe.py      — Path Efficiency
  m3_esr.py     — Encounter Safety Rate
  m4_ccr.py     — Collision / Crash Rate
  m5_bma.py     — Belief Map Accuracy (F1)
  m6_bmc.py     — Belief Map Coverage (Jaccard)
  m7_entropy.py — Shannon entropy
  m8_cv.py      — Consensus Variation
  m9_cor.py     — Comm Overhead Ratio
  m10_nr.py     — Network Reach
  m11_crep.py   — Trust–Reputation Consistency (C-Rep)
  m12_srep.py   — Final Reputation Stability (S-Rep)
  m13_spl.py    — Success-weighted Path Length
  m14_cc.py     — Connected Components (proxy)
  m15_msi.py    — Map Sharing Index
  m16_rr.py     — Reversal Rate
  m17_pl.py     — Planning Latency (PL_dec, PL_CBS, PLR)
  diagnostics.py— D1–D4
  aggregator.py — compute_all_metrics + CBS_TIMEOUT_SENTINEL_S
```

To add or revise a metric, edit exactly one of these files, then:

```bash
python -m runner.recompute_metrics --run-root results/…/YYYYMMDD-HHMMSS
```

## 17. Reproducibility notes

### Seed design

Every episode is driven by **two independent random streams**:

| Stream | Seeded by | Controls |
|--------|-----------|---------|
| **World RNG** (3 child streams) | `(experiment, seed_index)` | grid obstacle placement, archetype slot permutation, agent start/goal positions |
| **Episode RNG** | `(experiment, σ, N, seed_index)` | per-agent σ draws (`sample` mode), in-episode sensing noise |

- Aggregation mode and TTL are excluded from both seeds, so all mode/TTL
  variants for the same `(experiment, σ, N, seed_index)` see an **identical
  world** and identical noise realisations — only the fusion strategy differs.
- Within the world RNG, three child seeds (tagged `grid`, `comp|N`,
  `pos|N`) are derived via SHA-256 so that varying N does not pollute the
  grid or start/goal draws across fleet-size conditions.
- `utils.seeds._make_seed(experiment, seed_idx)` is the world seed.
- `utils.seeds._make_episode_seed(experiment, σ, N, seed_idx)` is the
  episode dynamics seed.

### Sensor noise model (σᵢ)

Each agent $i$ is assigned a per-step noise level $\sigma_i \ge 0$ that
controls two independent noise channels applied during sensing:

**Assignment rule** (controlled by `sigmas.assignment` in
`configs/experiment.yaml`):

$$
\sigma_i =
\begin{cases}
\sigma & \text{(\texttt{fixed}): all agents receive the condition value,} \\
\mathcal{U}[0,\,\sigma] & \text{(\texttt{sample}): each agent draws independently at episode start.}
\end{cases}
$$

**Obstacle-cell flip noise** (`sim/sensors.py → sense_local`):

Each cell $c$ within the FoV cone is observed with occupancy label
$o_i(c,t)$.  With flip probability $p_f(\sigma_i)$ the true label is
reversed:

$$
o_i(c,t) =
\begin{cases}
1 - \ell(c) & \text{with probability } p_f(\sigma_i),\\
\ell(c) & \text{otherwise,}
\end{cases}
\qquad p_f(\sigma_i) = \min\!\left(\tfrac{\sigma_i}{10},\; 0.5\right),
$$

where $\ell(c) \in \{0,1\}$ is the true cell occupancy.
At $\sigma_i = 5$ the flip probability saturates at 0.5 (maximum
label uncertainty); values beyond 5 provide no additional discrimination
power.

**Agent-position Gaussian noise** (`sim/sensors.py → sense_agents`):

When agent $i$ detects agent $j$ within its FoV, the reported position
$\hat{p}_{ij}(t)$ is perturbed by integer-rounded isotropic Gaussian noise:

$$
\hat{p}_{ij}(t)
= \mathrm{clip}\!\left(
    p_j(t) + \bigl[\,\mathcal{N}(0,\,\sigma_i^2)\;\;\mathcal{N}(0,\,\sigma_i^2)\,\bigr]^\top_{\text{rounded}},\;
    [0,\,G-1]^2
  \right),
$$

where $G$ is the grid size.  The noise std is $\sigma_i$ cells; $\sigma_i = 0$
yields noiseless observations.

**Why paths collapse at σ = 0:**  
With $\sigma_i = 0$ every agent observes ground truth, so SELF, UMEAN, and
TRUST receive identical inputs — the aggregation weights have no effect on
the fused belief map.  Divergence between modes only appears for $\sigma > 0$
(noisy senders are down-weighted by TRUST relative to UMEAN).

**Why Regime A paths are identical across aggregation modes:**  
Per §2.3 of the paper spec, the A\* planner in Regime A uses
$L_i(t) + LH_i(t)$ as its obstacle input, **not** $B_i(t)$.  Aggregation
in Regime A builds $B_i(t)$ internally (used for trust logging), but the
navigation decision is driven by the agent's own raw observations only.
Path differences between modes are therefore only observable in Regime B,
where the planner uses the fused $B_i(t) + BH_i(t)$.

The full experiment × scenario × σ matrix is driven by
`experiment.experiments` in `configs/experiment.yaml` (see
`utils.seeds.build_episode_list`).  All timings are wall-clock and
hardware-dependent; report CPU/RAM alongside figures.

## 18. Known limitations

- **Scenario composition** is still token lists / ratio templates under
  `scenarios:`; a YAML `mix: {A1: 0.4, …}` style is not implemented yet
  (see [`implementation_design.md` §14](implementation_design.md)).
- `sigma_i` (sensing noise) and `sigma_oracle` are independent knobs.
- E2 uses one fixed σ for the fleet; E1 / E3 / E4 sample per-agent σ
  in `[0, σ_condition]` per episode.
- REPUTATION fusion is unavailable in Regime A by design.
- A7 (EMCON) vessels never transmit and do not maintain TM / RP.
- D2 Reputation-Convergence-Speed still uses a pragmatic proxy
  (per-step RP traces are logged but not yet post-processed).
- `analysis/figures.py` produces the base six panels; extended
  camera-ready multi-panel layouts remain to be added.
