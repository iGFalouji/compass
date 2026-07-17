"""Run-level aggregation logger.

Per-episode artefacts (``episode.log``, ``encounters.log``,
``tensorboard/``, ``videos/``, ``metrics/metrics.parquet``) are written
by :func:`runner.episode.run_episode` directly into the condition folder
(see :mod:`runner.paths`).  This module is a thin aggregator that
collects the per-episode metric rows into a single run-level summary:

    <run_root>/
        metrics.parquet        — concatenation of all episode parquets
        episodes.jsonl         — one JSON record per episode (flat)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from runner.episode import EpisodeResult
from runner.metrics import compute_all_metrics
from runner.paths import episode_folder_name, condition_folder_name


class ExperimentLogger:
    """Collect per-episode metrics into a single run-level summary."""

    def __init__(self, run_root: str | Path):
        self.run_root = Path(run_root)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.run_root / "episodes.jsonl"
        self.parquet_path = self.run_root / "metrics.parquet"
        self._records: list[dict] = []

    def log_episode(self, result: EpisodeResult, episode_idx: int) -> None:
        metrics = compute_all_metrics(result)
        metrics["episode_idx"] = episode_idx
        metrics["tag"] = result.spec.tag
        metrics["episode_folder"] = episode_folder_name(result.spec)
        metrics["condition_folder"] = condition_folder_name(result.spec)
        if result.output_dir is not None:
            metrics["condition_dir"] = result.output_dir
        with self.jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(metrics, default=str) + "\n")
        self._records.append(metrics)

    def flush_parquet(self) -> None:
        if not self._records:
            return
        new_df = pd.DataFrame(self._records)
        if self.parquet_path.exists():
            existing = pd.read_parquet(self.parquet_path)
            new_df = pd.concat([existing, new_df], ignore_index=True)
        new_df.to_parquet(self.parquet_path, index=False)

    def close(self) -> None:
        self.flush_parquet()

    def load_metrics_df(self) -> pd.DataFrame:
        if self.parquet_path.exists():
            return pd.read_parquet(self.parquet_path)
        return pd.DataFrame(self._records)
