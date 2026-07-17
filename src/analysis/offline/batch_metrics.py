"""Stage 3 — Batch metrics: cross-episode metrics requiring multiple sigma levels.

M10_NR — Noise Resilience
--------------------------
Defined as the negative slope of a target metric (default: M1_NSR) with
respect to the noise level sigma:

    NR_X = -d(X)/d(sigma)

Estimated per "condition" (all variable dimensions except sigma) via
ordinary least-squares regression over the available sigma points.

A positive NR means the metric degrades with increasing noise (the
decentralised system is *resilient* — lower is better than a large
negative value).  NaN is returned when fewer than 2 distinct sigma levels
exist for a condition.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_m10_nr(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add (or overwrite) the M10_NR column using OLS slope across sigma.

    Parameters
    ----------
    df:
        Episode DataFrame.
    cfg:
        The ``batch.M10_NR`` sub-block from the config.

    Returns
    -------
    pd.DataFrame
        *df* with M10_NR column filled (NaN for conditions with < 2 sigma levels).
    """
    group_by: list[str] = cfg.get("group_by", [
        "experiment", "scenario", "aggregation", "ttl_payload", "fleet_size", "regime",
    ])
    target: str = cfg.get("target_metric", "M1_NSR")
    output_col: str = cfg.get("output_col", "M10_NR")

    if target not in df.columns:
        logger.warning("M10_NR: target column %r not in DataFrame; skipping", target)
        return df

    # Keep only the relevant columns for groupby
    available_group = [c for c in group_by if c in df.columns]
    if not available_group:
        logger.warning("M10_NR: none of group_by columns found; skipping")
        return df

    nr_values: dict[int, float] = {}  # df index -> NR value

    for keys, grp in df.groupby(available_group, observed=True):
        # grp rows share the same condition; vary in sigma and seed
        per_sigma = grp.groupby("sigma", observed=True)[target].mean()
        if len(per_sigma) < 2:
            # Only one sigma level — slope undefined
            for idx in grp.index:
                nr_values[idx] = float("nan")
            continue

        x = per_sigma.index.to_numpy(dtype=float)
        y = per_sigma.values.astype(float)

        # OLS: NR = -slope of y ~ x
        xm, ym = x.mean(), y.mean()
        denom = np.sum((x - xm) ** 2)
        slope = np.sum((x - xm) * (y - ym)) / denom if denom != 0 else 0.0
        nr = -float(slope)

        for idx in grp.index:
            nr_values[idx] = nr

    if output_col not in df.columns:
        df = df.copy()
        df[output_col] = float("nan")

    df = df.copy()
    df[output_col] = df.index.map(nr_values).astype(float)
    n_filled = df[output_col].notna().sum()
    logger.info("M10_NR: filled %d / %d rows", n_filled, len(df))
    return df
