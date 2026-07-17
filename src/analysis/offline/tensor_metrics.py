"""Stage 2 — Tensor metrics: recompute belief/trust-based metrics from .npz.

Each enabled tensor metric is computed per episode by loading
``tensors/{tag}.npz`` and returning a scalar that overwrites the
passthrough value.  Processing is parallelised with
``multiprocessing.Pool`` (one worker per tag).

Supported offline metrics
-------------------------
* **M7_ENT_offline** — Shannon entropy of final belief maps (N, G, G),
  averaged over agents.
* **M8_CV_offline**  — Mean standard deviation of per-cell belief values
  across agents (consensus variation).
* **D1_TA_offline**  — Trust accuracy: mean final trust of successful agents
  minus mean final trust of crashed agents (from trust tensors + agent_meta).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

# ── Per-worker globals ─────────────────────────────────────────────────────────
_TENSOR_DIR: Path | None = None
_ENABLED_METRICS: list[str] = []
_STATUS_MAP: dict[str, dict[int, str]] = {}  # tag -> {agent_id: final_status}


def _init_worker(tensor_dir: str, enabled: list[str], status_map_path: str) -> None:
    global _TENSOR_DIR, _ENABLED_METRICS, _STATUS_MAP
    _TENSOR_DIR = Path(tensor_dir)
    _ENABLED_METRICS = enabled
    if status_map_path and os.path.exists(status_map_path):
        import pickle
        with open(status_map_path, "rb") as fh:
            _STATUS_MAP = pickle.load(fh)


# ── Individual metric functions ────────────────────────────────────────────────

def _m7_ent(belief: np.ndarray) -> float:
    """Shannon entropy of belief_final (N, G, G), mean over agents."""
    vals = np.clip(belief, 1e-10, 1 - 1e-10)
    ent_per_agent = -np.mean(
        vals * np.log2(vals) + (1 - vals) * np.log2(1 - vals),
        axis=(1, 2),
    )
    return float(np.mean(ent_per_agent))


def _m8_cv(belief: np.ndarray) -> float:
    """Mean StdDev of per-cell belief across agents (consensus variation)."""
    # belief: (N, G, G)
    if belief.shape[0] < 2:
        return 0.0
    return float(np.mean(np.std(belief, axis=0)))


def _d1_ta(trust: np.ndarray, statuses: dict[int, str]) -> float:
    """Trust accuracy from trust_final (N, N) and per-agent final statuses."""
    n = trust.shape[0]
    succeeded, crashed = [], []
    for aid in range(n):
        row = trust[aid]
        peers = [trust[aid, j] for j in range(n) if j != aid and not np.isnan(trust[aid, j])]
        avg = float(np.mean(peers)) if peers else 0.5
        status = statuses.get(aid, "unknown")
        if status == "success":
            succeeded.append(avg)
        elif status == "collision":
            crashed.append(avg)
    if succeeded and crashed:
        return float(np.mean(succeeded) - np.mean(crashed))
    return 0.0


# ── Worker function ────────────────────────────────────────────────────────────

def _process_tag(tag: str) -> dict[str, Any]:
    result: dict[str, Any] = {"tag": tag}
    npz_path = _TENSOR_DIR / f"{tag}.npz"
    if not npz_path.exists():
        for metric in _ENABLED_METRICS:
            result[metric] = float("nan")
        return result

    data = np.load(npz_path, allow_pickle=True)
    belief = data.get("belief_final")
    trust = data.get("trust_final")

    if "M7_ENT_mean" in _ENABLED_METRICS and belief is not None:
        result["M7_ENT_mean"] = _m7_ent(belief)

    if "M8_CV" in _ENABLED_METRICS and belief is not None:
        result["M8_CV"] = _m8_cv(belief)

    if "D1_TA" in _ENABLED_METRICS and trust is not None:
        statuses = _STATUS_MAP.get(tag, {})
        result["D1_TA"] = _d1_ta(trust, statuses)

    return result


# ── Public API ─────────────────────────────────────────────────────────────────

def recompute_tensor_metrics(
    df: pd.DataFrame,
    tensor_dir: Path,
    tensor_cfg: dict,
    agent_meta: pd.DataFrame | None,
    n_workers: int,
    progress_file: Any,
) -> pd.DataFrame:
    """Recompute enabled tensor-level metrics and merge into *df*.

    Parameters
    ----------
    df:
        Episode DataFrame (passthrough output).
    tensor_dir:
        Path to the ``tensors/`` directory.
    tensor_cfg:
        The ``tensor:`` block from the config.
    agent_meta:
        ``agent_meta.parquet`` (used for D1_TA to get per-agent final_status).
    n_workers:
        Number of parallel worker processes.
    progress_file:
        File-like object for tqdm progress output (e.g., open progress.txt).

    Returns
    -------
    pd.DataFrame
        *df* with tensor-recomputed columns overwritten.
    """
    # Determine which output columns need recomputation
    col_map: dict[str, str] = {}  # metric_name -> output_col
    for name, cfg in tensor_cfg.items():
        if cfg.get("enabled", False):
            col_map[name] = cfg["output_col"]

    if not col_map:
        logger.info("Tensor stage: no metrics enabled, skipping")
        return df

    # Map internal keys to output columns
    output_cols = list(set(col_map.values()))
    logger.info("Tensor stage: recomputing %s from %d tags", output_cols, len(df))

    # Build status map for D1_TA if needed
    status_map_path = ""
    if "D1_TA" in output_cols and agent_meta is not None:
        import pickle, tempfile
        _sm: dict[str, dict[int, str]] = {}
        for tag, grp in agent_meta.groupby("tag"):
            _sm[tag] = dict(zip(grp["agent_id"].astype(int), grp["final_status"].str.lower()))
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as fh:
            pickle.dump(_sm, fh)
            status_map_path = fh.name

    enabled_output_cols = output_cols

    tags = df["tag"].tolist()
    chunk_results: list[dict] = []

    with mp.Pool(
        processes=n_workers,
        initializer=_init_worker,
        initargs=(str(tensor_dir), enabled_output_cols, status_map_path),
    ) as pool:
        for res in tqdm(
            pool.imap_unordered(_process_tag, tags, chunksize=32),
            total=len(tags),
            desc="tensor metrics",
            file=progress_file,
            dynamic_ncols=False,
        ):
            chunk_results.append(res)

    updates = pd.DataFrame(chunk_results).set_index("tag")
    # Overwrite columns in df
    for col in enabled_output_cols:
        if col in updates.columns:
            df = df.set_index("tag")
            df[col] = updates[col]
            df = df.reset_index()

    # Cleanup temp file
    if status_map_path and os.path.exists(status_map_path):
        os.unlink(status_map_path)

    logger.info("Tensor stage: done, overwrote %s", enabled_output_cols)
    return df
