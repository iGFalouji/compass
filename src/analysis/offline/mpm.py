"""Stage 0 — Middle Process Metrics (MPM) builder.

Produces one row per (tag, agent_id) with per-agent intermediate
measurements from which episode-level metrics can be recomputed
without re-running the simulator.

Schema
------
Identity columns (joined from episodes.parquet):
    tag, experiment, scenario, seed, seed_index, regime, aggregation,
    fleet_size, sigma, ttl_payload, architecture

Agent columns (from agent_meta.parquet):
    agent_id, archetype_id, sigma_i, comms,
    start_row, start_col, goal_row, goal_col

Timing / episode-length columns (from episodes.parquet via tag join):
    epoch_start  : str     — ISO-8601 wall-clock start of the episode
                             (source: episodes.parquet.datetime_start)
    total_steps  : int     — total simulation steps in the episode;
                             same for all agents in the same episode

MPM feature columns:
    nav_success  : int8    — 1 if final_status == 'success', else 0
    nav_stuck    : int8    — 1 if final_status == 'stuck',   else 0
    nav_crash    : int8    — 1 if final_status == 'crash',   else 0
    termination_step : int32   — step at which agent terminated
    OL           : float32 — Chebyshev distance start→goal
                             max(|goal_row-start_row|, |goal_col-start_col|)
                             Origin (0,0) = top-left; rows increase downward,
                             cols increase rightward.
    AL           : float32 — actual steps taken (= termination_step) for
                             successful agents; NaN for stuck/crash
    AL_all       : float32 — episode total_steps (same for all agents in
                             the episode).  In the simulator paths are
                             recorded for the full episode duration, so
                             len(paths)-1 = total_steps for every agent.
                             Use AL_all + PE_all to replicate the stored
                             M2_PE_mean from episodes.parquet.
    PE           : float32 — OL / AL for success agents, NaN otherwise
    PE_all       : float32 — OL / AL_all for all agents; matches the
                             online M2_PE_mean (averages stuck/crash too)
    n_reversals  : int32   — direction changes (already in agent_meta)
    n_encounters : int32   — total encounters involving this agent
                             (as agent_i or agent_j in encounters.parquet)

Optional columns (load_steps=True):
    PL_step_time_total_s : float32 — sum of per-step planner wall time
                                     (decentralised episodes; CBS = 0.0)

Optional columns (load_tensors=True):
    trust_mean_others : float32 — mean final trust toward all other agents
    rep_mean_others   : float32 — mean final reputation toward all other
                                  agents (NaN if has_reputation=False)

Optional columns (load_maps=True, requires raw_dir):
    agg_B     : bytes  — final fused belief map B_i (50×50 float32, row-major)
                         Deserialise: np.frombuffer(b, np.float32).reshape(50,50)
    agg_B_th  : bytes  — thresholded belief map (B_i > 0.5, 50×50 uint8)
                         Deserialise: np.frombuffer(b, np.uint8).reshape(50,50)
    bma       : float32 — per-agent corrected BMA (F1 vs GT obstacle mask);
                          absent cells in belief are counted as false-negatives

What does NOT belong in MPM
---------------------------
* agg_L (cumulative local perception) — not stored in aggregated data;
  for SELF architecture, agg_B ≡ agg_L (belief = local perception only)
* DL (local perception history)  — never stored in aggregated data
* cum_messages per agent         — fleet-wide counter only; not per-agent
* M4_CCR, M5_BMA                 — require full belief map union + GT grid
* M7_ENT, M8_CV                  — episode-level tensors only
* M9_COR                         — episode-level (fleet messages / fleet steps)
* M10_NR                         — batch metric (OLS across sigma levels)
* M11–M16                        — need per-step fleet-level data
"""

from __future__ import annotations

import logging
import os
import pickle
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from env.grid import CELL_OBSTACLE

log = logging.getLogger(__name__)

# ── Identity columns from episodes.parquet ────────────────────────────────────
_EPISODE_ID_COLS = [
    "tag", "experiment", "scenario", "seed", "seed_index",
    "regime", "aggregation", "fleet_size", "sigma",
    "ttl_payload", "architecture",
    "total_steps",    # episode duration — used for AL_all / PE_all
    "datetime_start", # wall-clock start of the episode (renamed → epoch_start)
]

# ── steps_E*.parquet file name pattern ────────────────────────────────────────
_STEPS_PATTERN = "steps_{exp}.parquet"


# ── Public entry point ────────────────────────────────────────────────────────

def build_mpm(
    aggregated_dir: Path | str,
    load_steps: bool = True,
    load_tensors: bool = False,
    load_maps: bool = False,
    raw_dir: Path | str | None = None,
    experiments: Sequence[str] | None = None,
    workers: int = 4,
) -> pd.DataFrame:
    """Build the Middle Process Metrics DataFrame.

    Parameters
    ----------
    aggregated_dir:
        Path to the directory containing ``episodes.parquet``,
        ``agent_meta.parquet``, ``encounters.parquet``, ``steps_E*.parquet``
        and the ``tensors/`` sub-folder.
    load_steps:
        When True, load ``steps_E*.parquet`` files to compute
        ``PL_step_time_total_s``.
    load_tensors:
        When True, load ``.npz`` tensors to compute
        ``trust_mean_others`` and ``rep_mean_others``.
    load_maps:
        When True, load belief maps from tensors and GT grids from raw pkl
        files to compute ``agg_B``, ``agg_B_th``, and ``bma`` per agent.
        Requires ``raw_dir``.
    raw_dir:
        Path to the raw experiment directory (contains per-seed sub-folders
        with ``metrics/episode_result.pkl``).  Required when
        ``load_maps=True``.
    experiments:
        Optional list of experiment IDs to include (e.g. ``['E1', 'E2']``).
        When None all experiments are included.
    workers:
        Number of parallel processes for the tensor stage (unused for the
        other stages which are vectorised pandas operations).

    Returns
    -------
    pd.DataFrame
        One row per (tag, agent_id).  Columns follow the schema above.
    """
    aggregated_dir = Path(aggregated_dir)

    # ── Stage A: base join agent_meta + episodes identity ─────────────────
    log.info("MPM Stage A — loading agent_meta + episodes …")
    df = _build_base(aggregated_dir, experiments)
    log.info("  base MPM: %d rows (agents × episodes)", len(df))

    # ── Stage B: encounter counts ──────────────────────────────────────────
    log.info("MPM Stage B — computing encounter counts …")
    df = _add_encounters(df, aggregated_dir)

    # ── Stage C: planner timing from steps files ───────────────────────────
    if load_steps:
        log.info("MPM Stage C — loading steps for PL_step_time_total_s …")
        df = _add_planner_time(df, aggregated_dir, experiments)
    else:
        df["PL_step_time_total_s"] = float("nan")
        log.info("MPM Stage C — skipped (load_steps=False)")

    # ── Stage D: trust/reputation means from tensors ──────────────────────
    if load_tensors:
        log.info("MPM Stage D — loading tensors for trust/rep means …")
        df = _add_tensor_means(df, aggregated_dir, workers)
    else:
        df["trust_mean_others"] = float("nan")
        df["rep_mean_others"] = float("nan")
        log.info("MPM Stage D — skipped (load_tensors=False)")

    # ── Stage E: belief maps + BMA from tensors + raw pkl ─────────────────
    if load_maps:
        if raw_dir is None:
            raise ValueError("load_maps=True requires raw_dir to be specified")
        log.info("MPM Stage E — loading belief maps + GT grids for agg_B/agg_B_th/bma …")
        df = _add_belief_maps(df, aggregated_dir, Path(raw_dir))
    else:
        df["agg_B"]    = None
        df["agg_B_th"] = None
        df["bma"]      = float("nan")
        log.info("MPM Stage E — skipped (load_maps=False)")

    return df.reset_index(drop=True)


# ── Stage A helpers ───────────────────────────────────────────────────────────

def _build_base(aggregated_dir: Path, experiments: Sequence[str] | None) -> pd.DataFrame:
    """Join agent_meta with episodes identity columns; compute OL / AL / PE."""
    eps = pd.read_parquet(aggregated_dir / "episodes.parquet", columns=_EPISODE_ID_COLS)
    if experiments is not None:
        eps = eps[eps["experiment"].isin(experiments)]

    meta = pd.read_parquet(aggregated_dir / "agent_meta.parquet")
    # Keep only tags that are in the filtered episodes
    meta = meta[meta["tag"].isin(eps["tag"].unique())]

    # Join
    df = meta.merge(eps, on="tag", how="left")

    # ── nav status one-hot ────────────────────────────────────────────────
    df["nav_success"] = (df["final_status"] == "success").astype("int8")
    df["nav_stuck"]   = (df["final_status"] == "stuck").astype("int8")
    df["nav_crash"]   = (df["final_status"] == "crash").astype("int8")

    # ── optimal path length (Chebyshev) ───────────────────────────────────
    # max(|Δrow|, |Δcol|) — correct for 8-directional grid movement.
    # Origin (0,0) is top-left; row increases downward, col increases rightward.
    df["OL"] = np.maximum(
        (df["goal_row"] - df["start_row"]).abs(),
        (df["goal_col"] - df["start_col"]).abs(),
    ).astype("float32")

    # ── actual path length = termination_step for success, NaN otherwise ──
    # Matches the user definition: AL is the path to goal, only meaningful
    # when the agent succeeded.
    df["AL"] = df["termination_step"].where(df["nav_success"] == 1).astype("float32")

    # ── actual path length for ALL agents (matches online M2_PE_mean) ──────
    # In the simulator, paths are recorded for EVERY step of the episode
    # regardless of when an agent terminated.  So len(paths[aid]) - 1 =
    # total_steps for all agents.  We use total_steps (from episodes.parquet)
    # as AL_all to exactly replicate the stored M2_PE_mean.
    df["AL_all"] = df["total_steps"].astype("float32")

    # ── path efficiency (success-only) ────────────────────────────────────
    df["PE"] = (df["OL"] / df["AL"]).where(df["AL"] > 0).astype("float32")

    # ── path efficiency (all agents — matches episodes.parquet M2_PE_mean) ─
    df["PE_all"] = (df["OL"] / df["AL_all"]).where(df["AL_all"] > 0).astype("float32")

    # ── n_reversals already present ───────────────────────────────────────
    # (direction changes = heading reversals, stored in agent_meta)

    # ── rename datetime_start → epoch_start ──────────────────────────────
    if "datetime_start" in df.columns:
        df = df.rename(columns={"datetime_start": "epoch_start"})

    # Clean up redundant agent_meta columns that are not part of MPM schema
    df = df.drop(columns=["final_status", "heading_initial",
                           "fov_deg", "dov_cells", "cr_cells", "mc_steps"],
                 errors="ignore")

    return df


# ── Stage B helpers ───────────────────────────────────────────────────────────

def _add_encounters(df: pd.DataFrame, aggregated_dir: Path) -> pd.DataFrame:
    """Add n_encounters column (total encounters per agent per episode)."""
    enc = pd.read_parquet(aggregated_dir / "encounters.parquet", columns=["tag", "agent_i", "agent_j"])

    # Count as agent_i
    ci = enc.groupby(["tag", "agent_i"]).size().rename("_enc_i").reset_index()
    ci.columns = ["tag", "agent_id", "_enc_i"]

    # Count as agent_j
    cj = enc.groupby(["tag", "agent_j"]).size().rename("_enc_j").reset_index()
    cj.columns = ["tag", "agent_id", "_enc_j"]

    enc_counts = ci.merge(cj, on=["tag", "agent_id"], how="outer").fillna(0)
    enc_counts["n_encounters"] = (enc_counts["_enc_i"] + enc_counts["_enc_j"]).astype("int32")
    enc_counts = enc_counts[["tag", "agent_id", "n_encounters"]]

    df = df.merge(enc_counts, on=["tag", "agent_id"], how="left")
    df["n_encounters"] = df["n_encounters"].fillna(0).astype("int32")
    return df


# ── Stage C helpers ───────────────────────────────────────────────────────────

def _add_planner_time(
    df: pd.DataFrame,
    aggregated_dir: Path,
    experiments: Sequence[str] | None,
) -> pd.DataFrame:
    """Sum planner_step_time_s per (tag, agent_id) from steps_E*.parquet files."""
    all_exps = experiments or _infer_experiments(aggregated_dir)
    pl_parts: list[pd.DataFrame] = []

    for exp in all_exps:
        fpath = aggregated_dir / _STEPS_PATTERN.format(exp=exp)
        if not fpath.exists():
            log.warning("  steps file not found: %s — skipping", fpath)
            continue
        log.info("  loading %s …", fpath.name)
        steps = pd.read_parquet(fpath, columns=["tag", "agent_id", "planner_step_time_s"])
        # Filter to only tags present in df (respects experiment filter)
        if experiments is not None:
            steps = steps[steps["tag"].isin(df["tag"].unique())]
        pl = (
            steps.groupby(["tag", "agent_id"])["planner_step_time_s"]
            .sum()
            .reset_index()
            .rename(columns={"planner_step_time_s": "PL_step_time_total_s"})
        )
        pl_parts.append(pl)

    if pl_parts:
        pl_all = pd.concat(pl_parts, ignore_index=True)
        pl_all["PL_step_time_total_s"] = pl_all["PL_step_time_total_s"].astype("float32")
        df = df.merge(pl_all, on=["tag", "agent_id"], how="left")
    else:
        df["PL_step_time_total_s"] = float("nan")

    return df


# ── Stage D helpers ───────────────────────────────────────────────────────────

def _add_tensor_means(
    df: pd.DataFrame,
    aggregated_dir: Path,
    workers: int,
) -> pd.DataFrame:
    """Load .npz tensors to compute mean trust/reputation toward others."""
    tensor_dir = aggregated_dir / "tensors"
    tags = df["tag"].unique()
    n_tags = len(tags)

    results: list[dict] = []
    for i, tag in enumerate(tags):
        fpath = tensor_dir / f"{tag}.npz"
        if not fpath.exists():
            continue
        try:
            npz = np.load(fpath)
            n = int(npz["n_agents"])
            trust = npz["trust_final"]  # (n, n) float32
            has_rep = bool(npz["has_reputation"])
            rep = npz["reputation_final"] if has_rep else None  # (n, n) or None

            for aid in range(n):
                # Exclude self (diagonal) when computing mean
                others = [j for j in range(n) if j != aid]
                t_mean = float(trust[aid, others].mean()) if others else float("nan")
                r_mean = float(rep[aid, others].mean()) if (rep is not None and others) else float("nan")
                results.append({
                    "tag": tag,
                    "agent_id": aid,
                    "trust_mean_others": t_mean,
                    "rep_mean_others": r_mean,
                })
        except Exception as exc:  # noqa: BLE001
            log.warning("  failed to load tensor %s: %s", tag, exc)

        if (i + 1) % 500 == 0:
            log.info("  tensors processed: %d / %d", i + 1, n_tags)

    if results:
        trust_df = pd.DataFrame(results)
        trust_df["trust_mean_others"] = trust_df["trust_mean_others"].astype("float32")
        trust_df["rep_mean_others"]   = trust_df["rep_mean_others"].astype("float32")
        df = df.merge(trust_df, on=["tag", "agent_id"], how="left")
    else:
        df["trust_mean_others"] = float("nan")
        df["rep_mean_others"]   = float("nan")

    return df


# ── Stage E helpers ───────────────────────────────────────────────────────────

_TAG_RE = re.compile(r"^(.+_seed\d{3})_(.+)$")


def _tag_to_raw_pkl(raw_dir: Path, tag: str) -> Path:
    """Map an episode tag to its episode_result.pkl path under raw_dir."""
    m = _TAG_RE.match(tag)
    if not m:
        raise ValueError(f"Cannot parse tag into seed/condition parts: {tag!r}")
    return raw_dir / m.group(1) / m.group(2) / "metrics" / "episode_result.pkl"


def _bma_from_array(belief: np.ndarray, gt: np.ndarray) -> float:
    """Corrected F1 of thresholded belief vs GT obstacle mask.

    Cells absent from belief are 0.0 → not predicted as obstacle.
    GT obstacle cells with 0.0 belief → false negatives (recall penalty).
    """
    gt_obs = gt == CELL_OBSTACLE
    pred = belief > 0.5
    tp = int((pred & gt_obs).sum())
    fp = int((pred & ~gt_obs).sum())
    fn = int((~pred & gt_obs).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0 else 0.0
    )


def _add_belief_maps(
    df: pd.DataFrame,
    aggregated_dir: Path,
    raw_dir: Path,
) -> pd.DataFrame:
    """Load belief tensors + GT grids to add agg_B, agg_B_th, and bma columns."""
    tensor_dir = aggregated_dir / "tensors"
    tags = df["tag"].unique()
    n_tags = len(tags)

    results: list[dict] = []
    for i, tag in enumerate(tags):
        tensor_path = tensor_dir / f"{tag}.npz"
        pkl_path = _tag_to_raw_pkl(raw_dir, tag)

        if not tensor_path.exists():
            log.warning("  tensor not found: %s — skipping", tensor_path)
            continue
        if not pkl_path.exists():
            log.warning("  pkl not found: %s — skipping", pkl_path)
            continue

        try:
            npz = np.load(tensor_path)
            belief = npz["belief_final"]   # (n_agents, 50, 50) float32
            n = belief.shape[0]

            with open(pkl_path, "rb") as fh:
                result = pickle.load(fh)
            gt = result.grid_obstacle_mask  # (50, 50) int8

            for aid in range(n):
                arr = belief[aid]  # (50, 50) float32
                results.append({
                    "tag": tag,
                    "agent_id": aid,
                    "agg_B":    arr.astype(np.float32).tobytes(),
                    "agg_B_th": (arr > 0.5).astype(np.uint8).tobytes(),
                    "bma":      _bma_from_array(arr, gt),
                })
        except Exception as exc:  # noqa: BLE001
            log.warning("  failed to process %s: %s", tag, exc)

        if (i + 1) % 200 == 0:
            log.info("  maps processed: %d / %d", i + 1, n_tags)

    if results:
        maps_df = pd.DataFrame(results)
        maps_df["bma"] = maps_df["bma"].astype("float32")
        df = df.merge(maps_df, on=["tag", "agent_id"], how="left")
    else:
        df["agg_B"]    = None
        df["agg_B_th"] = None
        df["bma"]      = float("nan")

    return df


# ── Utility ───────────────────────────────────────────────────────────────────

def _infer_experiments(aggregated_dir: Path) -> list[str]:
    """Detect available experiments from steps_E*.parquet filenames."""
    return sorted(
        p.stem.split("_", 1)[1]
        for p in aggregated_dir.glob("steps_*.parquet")
    )
