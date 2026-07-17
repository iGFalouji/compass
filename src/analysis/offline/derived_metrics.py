"""Stage 4 — Derived metrics assembled from other columns in the DataFrame.

NQG — Navigation Quality Gap
------------------------------
Defined per (experiment, fleet_size, sigma):

    NQG = NSR_oracle(sigma, fleet_size) - NSR_best_decentralised(sigma, fleet_size)

Interpretation
    * NQG > 0 : oracle outperforms the best decentralised mode
      (the gap measures how much is *left on the table*).
    * NQG ≈ 0 : decentralised best mode matches the oracle.
    * NQG < 0 : decentralised mode beats oracle (only possible if CBS
      timed out, thus degrading the oracle result).

Oracle NSR is the mean M1_NSR of rows whose ``architecture`` matches
``oracle_architecture`` (default: "centralised").

Best-decentralised NSR is the maximum mean M1_NSR across all aggregation
modes whose ``architecture`` is in ``decentralised_architectures``
(default: ["decentralised"]).

One NQG value is assigned to **every row** in the group, so that the
column can be sliced and plotted directly.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_nqg(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add (or overwrite) the NQG column.

    Parameters
    ----------
    df:
        Episode DataFrame (must contain ``architecture``, the NSR column,
        and the groupby columns).
    cfg:
        The ``derived.NQG`` sub-block from the config.

    Returns
    -------
    pd.DataFrame
        *df* with NQG column added.
    """
    oracle_arch: str = cfg.get("oracle_architecture", "centralised")
    dec_archs: list[str] = cfg.get("decentralised_architectures", ["decentralised"])
    group_by: list[str] = cfg.get("group_by", ["experiment", "fleet_size", "sigma"])
    nsr_col: str = cfg.get("nsr_col", "M1_NSR")
    output_col: str = cfg.get("output_col", "NQG")

    if nsr_col not in df.columns:
        logger.warning("NQG: column %r not found; skipping", nsr_col)
        return df
    if "architecture" not in df.columns:
        logger.warning("NQG: 'architecture' column not found; skipping")
        return df

    available_group = [c for c in group_by if c in df.columns]

    nqg_values: dict[int, float] = {}

    for keys, grp in df.groupby(available_group, observed=True):
        oracle_rows = grp[grp["architecture"] == oracle_arch]
        dec_rows = grp[grp["architecture"].isin(dec_archs)]

        if oracle_rows.empty or dec_rows.empty:
            for idx in grp.index:
                nqg_values[idx] = float("nan")
            continue

        oracle_nsr = float(oracle_rows[nsr_col].mean())

        # Best decentralised: max mean NSR across aggregation modes
        best_dec = float(dec_rows.groupby("aggregation", observed=True)[nsr_col].mean().max())

        nqg = oracle_nsr - best_dec

        for idx in grp.index:
            nqg_values[idx] = nqg

    df = df.copy()
    df[output_col] = df.index.map(nqg_values).astype(float)
    n_filled = df[output_col].notna().sum()
    logger.info("NQG: filled %d / %d rows (oracle_arch=%r)", n_filled, len(df), oracle_arch)
    return df
