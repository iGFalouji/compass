"""Offline metrics runner — main orchestrator.

Stages
------
0. MPM          — build Middle Process Metrics (one row per agent × episode)
1. Passthrough  — load + filter columns from episodes.parquet
2. Tensor       — optional recomputation from tensors/{tag}.npz
3. Batch        — cross-episode metrics (M10_NR)
4. Derived      — assembled metrics (NQG)
5. Output       — write parquet + progress log + report
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from analysis.offline.passthrough import load_passthrough
from analysis.offline.tensor_metrics import recompute_tensor_metrics
from analysis.offline.batch_metrics import compute_m10_nr
from analysis.offline.derived_metrics import compute_nqg
from analysis.offline.mpm import build_mpm

logger = logging.getLogger(__name__)

# ── Progress file wrapper ──────────────────────────────────────────────────────

class _ProgressWriter:
    """Thin wrapper so tqdm can write to a plain text file (tail -F compatible)."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._fh = path.open("w", buffering=1)

    def write(self, s: str) -> int:
        self._fh.write(s)
        self._fh.flush()
        return len(s)

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def log(self, msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.write(f"[{ts}] {msg}\n")


# ── Config helpers ─────────────────────────────────────────────────────────────

def _load_config(config_path: Path) -> dict:
    with config_path.open() as fh:
        return yaml.safe_load(fh)


def _resolve_workers(cfg_workers: Any) -> int:
    if cfg_workers is None:
        return max(1, min((os.cpu_count() or 2) // 2, 16))
    return int(cfg_workers)


def _run_tag(cfg: dict) -> str:
    tag = cfg.get("destination", {}).get("run_tag")
    if tag:
        return str(tag)
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ── Report builder ─────────────────────────────────────────────────────────────

def _df_to_ascii(df_: pd.DataFrame) -> str:
    """Lightweight DataFrame → plain text table (no tabulate required)."""
    lines = ["```"]
    lines.append(df_.to_string())
    lines.append("```")
    return "\n".join(lines)


def _write_report(out_dir: Path, df: pd.DataFrame, cfg: dict, elapsed_s: float) -> None:
    metric_cols = [c for c in df.columns if c not in cfg.get("identity_columns", [])]
    n_nan = df[metric_cols].isna().sum()
    nan_summary = "\n".join(
        f"  {col}: {cnt} NaN" for col, cnt in n_nan.items() if cnt > 0
    )

    report = f"""# COMPASS Offline Metrics — Run Report

**Generated:** {datetime.now(timezone.utc).isoformat()}  
**Run tag:**   {out_dir.name}  
**Output:**    `{out_dir}/metrics_offline.parquet`

---

## Dataset

| | |
|---|---|
| Source | `{cfg['source']['aggregated_dir']}` |
| Episodes | {len(df)} |
| Columns (total) | {len(df.columns)} |
| Identity columns | {len(cfg.get('identity_columns', []))} |
| Metric columns | {len(metric_cols)} |
| Elapsed | {elapsed_s:.1f} s |

---

## Metric Columns

```
{chr(10).join(metric_cols)}
```

---

## NaN Summary

{nan_summary if nan_summary else "No NaN values in metric columns."}

---

## Stage Summary

| Stage | Details |
|-------|---------|
| MPM | `{"enabled" if cfg.get("mpm", {}).get("enabled") else "disabled"}` |
| Passthrough | Columns from `episodes.parquet` |
| Tensor | `{"enabled" if any(v.get("enabled") for v in cfg.get("tensor", {}).values()) else "disabled"}` |
| Batch metrics | `{', '.join(k for k, v in cfg.get('batch', {}).items() if isinstance(v, dict) and v.get('enabled', True)) or 'disabled'}` |
| Derived NQG | `{"enabled" if cfg.get("derived", {}).get("NQG", {}).get("enabled") else "disabled"}` |

---

## Experiments Summary

    {_df_to_ascii(df.groupby(['experiment', 'regime', 'aggregation'])['M1_NSR'].agg(['count', 'mean']).rename(columns={'count': 'n', 'mean': 'NSR_mean'}).round(3)) if 'M1_NSR' in df.columns and 'experiment' in df.columns else "N/A"}

---

## NQG Summary (if computed)

{_df_to_ascii(df.groupby(['experiment', 'fleet_size', 'sigma'])['NQG'].agg(['mean', 'min', 'max']).round(3)) if 'NQG' in df.columns and df['NQG'].notna().any() else "NQG not computed or all NaN."}
"""
    (out_dir / "report.md").write_text(report)
    logger.info("Wrote report.md → %s", out_dir / "report.md")


# ── Main entry point ───────────────────────────────────────────────────────────

def run(config_path: Path, dry_run: bool = False) -> Path:
    """Execute the full offline metrics pipeline.

    Parameters
    ----------
    config_path:
        Path to ``offline_metrics.yaml``.
    dry_run:
        If True, run all stages but skip writing output files.

    Returns
    -------
    Path
        Output directory created for this run.
    """
    cfg = _load_config(config_path)
    t0 = time.monotonic()

    aggregated_dir = Path(cfg["source"]["aggregated_dir"])
    raw_dir_cfg = cfg["source"].get("raw_dir")
    raw_dir = Path(raw_dir_cfg) if raw_dir_cfg else None
    tensor_dir = aggregated_dir / "tensors"

    results_dir = Path(cfg["destination"]["results_dir"])
    tag = _run_tag(cfg)
    out_dir = results_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    # Progress file (tail -F compatible)
    progress_path = out_dir / "progress.txt"
    pw = _ProgressWriter(progress_path)
    pw.log(f"=== COMPASS offline metrics | run {tag} ===")
    pw.log(f"source      : {aggregated_dir}")
    pw.log(f"output      : {out_dir}")
    pw.log(f"config      : {config_path}")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    # Save config snapshot
    shutil.copy(config_path, out_dir / "config_snapshot.yaml")

    # ── Stage 0: MPM ──────────────────────────────────────────────────────────
    mpm_cfg = cfg.get("mpm", {})
    mpm_df: pd.DataFrame | None = None
    if mpm_cfg.get("enabled", False):
        pw.log("Stage 0/4 — MPM (Middle Process Metrics) …")
        n_workers = _resolve_workers(cfg.get("workers"))
        mpm_experiments  = mpm_cfg.get("experiments")  # None = all
        mpm_load_steps   = mpm_cfg.get("load_steps",   True)
        mpm_load_tensors = mpm_cfg.get("load_tensors", False)
        mpm_load_maps    = mpm_cfg.get("load_maps",    False)
        pw.log(f"  load_steps={mpm_load_steps}  load_tensors={mpm_load_tensors}"
               f"  load_maps={mpm_load_maps}"
               f"  experiments={mpm_experiments or 'all'}  workers={n_workers}")

        mpm_df = build_mpm(
            aggregated_dir=aggregated_dir,
            load_steps=mpm_load_steps,
            load_tensors=mpm_load_tensors,
            load_maps=mpm_load_maps,
            raw_dir=raw_dir,
            experiments=mpm_experiments,
            workers=n_workers,
        )
        pw.log(f"  MPM built: {mpm_df.shape[0]} rows × {mpm_df.shape[1]} cols")

        if not dry_run:
            mpm_filename = mpm_cfg.get("output_filename", "mpm.parquet")
            mpm_out = out_dir / mpm_filename
            mpm_df.to_parquet(mpm_out, index=False)
            pw.log(f"  Saved MPM → {mpm_out}")
            pw.log(f"  size: {mpm_out.stat().st_size / 1024:.0f} KB")
    else:
        pw.log("Stage 0/4 — MPM disabled, skipping")

    # ── Stage 1: Passthrough ──────────────────────────────────────────────────
    pw.log("Stage 1/4 — passthrough from episodes.parquet …")
    df = load_passthrough(
        aggregated_dir=aggregated_dir,
        identity_columns=cfg.get("identity_columns", []),
        passthrough_cfg=cfg.get("passthrough", {}),
    )
    pw.log(f"  loaded {len(df)} episodes, {len(df.columns)} columns")

    # Override M5_BMA_mean with corrected per-agent BMA aggregated from MPM.
    # The passthrough value was computed online with the old (buggy) m5_bma.py
    # which under-counted false negatives for unseen GT obstacle cells.
    if (
        mpm_df is not None
        and "bma" in mpm_df.columns
        and mpm_df["bma"].notna().any()
    ):
        bma_ep = (
            mpm_df.groupby("tag")["bma"]
            .mean()
            .rename("M5_BMA_mean")
            .reset_index()
        )
        bma_ep["M5_BMA_mean"] = bma_ep["M5_BMA_mean"].astype("float32")
        if "M5_BMA_mean" in df.columns:
            df = df.drop(columns=["M5_BMA_mean"])
        df = df.merge(bma_ep, on="tag", how="left")
        pw.log("  M5_BMA_mean overridden from MPM corrected per-agent BMA")

    # ── Stage 2: Tensor metrics ───────────────────────────────────────────────
    tensor_cfg = cfg.get("tensor", {})
    any_tensor_enabled = any(v.get("enabled", False) for v in tensor_cfg.values())

    if any_tensor_enabled:
        pw.log("Stage 2/4 — tensor-level recomputation …")
        n_workers = _resolve_workers(cfg.get("workers"))
        pw.log(f"  workers: {n_workers}")

        # Load agent_meta for D1_TA if needed
        agent_meta = None
        d1_cfg = tensor_cfg.get("D1_TA_offline", {})
        if d1_cfg.get("enabled", False):
            meta_path = aggregated_dir / "agent_meta.parquet"
            if meta_path.exists():
                agent_meta = pd.read_parquet(meta_path)

        df = recompute_tensor_metrics(
            df=df,
            tensor_dir=tensor_dir,
            tensor_cfg=tensor_cfg,
            agent_meta=agent_meta,
            n_workers=n_workers,
            progress_file=pw,
        )
        pw.log("  tensor stage done")
    else:
        pw.log("Stage 2/4 — tensor stage disabled, skipping")

    # ── Stage 3: Batch metrics ────────────────────────────────────────────────
    pw.log("Stage 3/4 — batch metrics …")
    batch_cfg = cfg.get("batch", {})
    for batch_key, batch_entry in batch_cfg.items():
        if not isinstance(batch_entry, dict):
            continue
        if batch_entry.get("enabled", True):
            df = compute_m10_nr(df, batch_entry)
            pw.log(f"  {batch_key} computed → {batch_entry.get('output_col', batch_key)}")
        else:
            pw.log(f"  {batch_key} disabled")

    # ── Stage 4: Derived metrics ──────────────────────────────────────────────
    pw.log("Stage 4/4 — derived metrics (NQG) …")
    derived_cfg = cfg.get("derived", {})
    nqg_cfg = derived_cfg.get("NQG", {})
    if nqg_cfg.get("enabled", True):
        df = compute_nqg(df, nqg_cfg)
        pw.log("  NQG computed")
    else:
        pw.log("  NQG disabled")

    elapsed = time.monotonic() - t0
    pw.log(f"All stages done in {elapsed:.1f}s")

    # ── Output ────────────────────────────────────────────────────────────────
    if not dry_run:
        out_parquet = out_dir / "metrics_offline.parquet"
        df.to_parquet(out_parquet, index=False)
        pw.log(f"Saved parquet → {out_parquet}")
        pw.log(f"  shape: {df.shape[0]} rows × {df.shape[1]} cols")
        pw.log(f"  size: {out_parquet.stat().st_size / 1024:.0f} KB")

        _write_report(out_dir, df, cfg, elapsed)
        pw.log(f"Wrote report → {out_dir / 'report.md'}")

    pw.log("DONE")
    pw.close()

    logger.info("Offline metrics run complete: %s", out_dir)
    return out_dir
