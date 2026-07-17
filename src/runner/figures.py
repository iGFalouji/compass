"""Legacy figure helper kept for backwards compatibility."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _save(fig, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(parquet_path: str, output_dir: str) -> None:
    df = pd.read_parquet(parquet_path)
    out = Path(output_dir)

    fig, ax = plt.subplots(figsize=(4, 3))
    grp = df.groupby("aggregation")["M1_NSR"].mean()
    ax.bar(grp.index, grp.values)
    ax.set_ylabel("NSR")
    _save(fig, out, "legacy_nsr_by_mode")
