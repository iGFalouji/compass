"""Stage 1 — Passthrough: select pre-computed columns from episodes.parquet."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def load_passthrough(
    aggregated_dir: Path,
    identity_columns: list[str],
    passthrough_cfg: dict,
) -> pd.DataFrame:
    """Return a DataFrame with identity + enabled passthrough metric columns.

    Parameters
    ----------
    aggregated_dir:
        Directory containing ``episodes.parquet``.
    identity_columns:
        Always-included columns (tag, experiment, sigma, …).
    passthrough_cfg:
        The ``passthrough:`` block from ``offline_metrics.yaml``.
        Each key is a column name; ``enabled: true`` includes it.

    Returns
    -------
    pd.DataFrame
        One row per episode with identity + selected metric columns.
    """
    path = aggregated_dir / "episodes.parquet"
    if not path.exists():
        raise FileNotFoundError(f"episodes.parquet not found at {path}")

    df = pd.read_parquet(path)
    logger.info("Loaded episodes.parquet: %d rows × %d cols", *df.shape)

    enabled_metrics = [
        col for col, cfg in passthrough_cfg.items()
        if cfg.get("enabled", True) and col in df.columns
    ]
    missing = [
        col for col, cfg in passthrough_cfg.items()
        if cfg.get("enabled", True) and col not in df.columns
    ]
    if missing:
        logger.warning("Passthrough columns not found in episodes.parquet: %s", missing)

    # Build final column list: identity first, then metrics
    available_identity = [c for c in identity_columns if c in df.columns]
    missing_id = [c for c in identity_columns if c not in df.columns]
    if missing_id:
        logger.debug("Identity columns not in episodes.parquet: %s", missing_id)

    keep = list(dict.fromkeys(available_identity + enabled_metrics))  # preserve order, dedup
    out = df[keep].copy()
    logger.info(
        "Passthrough stage: %d identity + %d metric columns selected",
        len(available_identity), len(enabled_metrics),
    )
    return out
