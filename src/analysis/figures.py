"""Generate paper figure artifacts from metrics."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import argparse


def _save(fig, out_dir: Path, base: str) -> None:
    fig.savefig(out_dir / f"{base}.pdf", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{base}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all(metrics_path: Path, out_dir: Path) -> None:
    # TODO(acsos-v2): implement full multi-panel paper layouts for Figs 1-6.
    df = pd.read_parquet(metrics_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fig1
    fig, ax = plt.subplots(figsize=(8, 3))
    grp = df.groupby("aggregation")["M2_PE_mean"].mean().sort_values()
    ax.bar(grp.index, grp.values)
    ax.set_ylabel("PE")
    _save(fig, out_dir, "fig1_nqg_headline")

    # Fig2
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(df.index, df["M5_BMA_mean"].fillna(0), label="BMA")
    ax.plot(df.index, df["M6_BMC_mean"].fillna(0), label="BMC")
    ax.legend()
    _save(fig, out_dir, "fig2_cooperation")

    # Fig3
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(df.index, df["M7_ENT_mean"].fillna(0), label="ENT")
    ax.legend()
    _save(fig, out_dir, "fig3_trust_dynamics")

    # Fig4
    fig, ax = plt.subplots(figsize=(8, 3))
    for regime, sub in df.groupby("regime"):
        ax.plot(sub["M1_NSR"].values, label=str(regime))
    ax.legend()
    _save(fig, out_dir, "fig4_noise_resilience")

    # Fig5
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.scatter(df.get("M17_PL_CBS", pd.Series(dtype=float)), df.get("M17_PL_dec", pd.Series(dtype=float)))
    ax.set_xlabel("PL_CBS")
    ax.set_ylabel("PL_dec")
    _save(fig, out_dir, "fig5_scalability")

    # Fig6
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.scatter(df.get("M2_PE_mean", pd.Series(dtype=float)), df.get("M9_COR", pd.Series(dtype=float)))
    ax.set_xlabel("NQG proxy")
    ax.set_ylabel("CCR proxy")
    _save(fig, out_dir, "fig6_pareto_frontier")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    generate_all(Path(args.results) / "metrics.parquet", Path(args.output))


if __name__ == "__main__":
    main()
