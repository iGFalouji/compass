"""Post-hoc statistical analysis and figure generation for COMPASS results.

Goal
----
Entry point for all post-experiment analysis.  Reads the metrics.parquet
produced by run_experiment.py and either runs statistical tests, generates
paper figures, or both.

Usage
-----
    # From the repo root (venv activated):
    python src/run_analysis.py                  # stats + figures
    python src/run_analysis.py --stats-only
    python src/run_analysis.py --figures-only
    python src/run_analysis.py --parquet results/metrics.parquet \
                                --figures-dir results/figures

References
----------
runner/stats.py, runner/figures.py.
"""

import argparse

import pandas as pd

from runner.stats import kruskal_wallis, dunn_posthoc, bootstrap_ci
from runner.figures import generate_all_figures

AGGREGATION_MODES = ["SELF", "UMEAN", "TRUST", "REPUTATION"]


def run_stats(df: pd.DataFrame) -> None:
    """Print Kruskal-Wallis + Dunn post-hoc + Bootstrap CI for key metrics."""
    print("\n── Statistical Analysis ──────────────────────────────────────")

    for regime in ("A", "B"):
        sub = df[df["regime"] == regime]
        if sub.empty:
            continue
        print(f"\nRegime {regime} — NSR across aggregation modes")
        groups = [
            sub[sub["aggregation"] == m]["M1_NSR"].dropna().values
            for m in AGGREGATION_MODES
        ]
        if any(len(g) == 0 for g in groups):
            print("  (insufficient data for one or more modes)")
            continue

        stat, p = kruskal_wallis(*groups)
        print(f"  Kruskal-Wallis: H={stat:.3f}, p={p:.4f}")

        if p < 0.05:
            dunn = dunn_posthoc(groups, AGGREGATION_MODES)
            print(dunn.to_string())

        trust_group = groups[AGGREGATION_MODES.index("TRUST")]
        if len(trust_group) > 1:
            lo, hi = bootstrap_ci(trust_group)
            print(f"  TRUST NSR 95% BCa CI: [{lo:.3f}, {hi:.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="COMPASS post-hoc analysis: statistics and figure generation."
    )
    parser.add_argument(
        "--parquet",
        default="results/metrics.parquet",
        help="Path to metrics.parquet (default: results/metrics.parquet)",
    )
    parser.add_argument(
        "--figures-dir",
        default="results/figures",
        help="Output directory for figures (default: results/figures)",
    )
    parser.add_argument(
        "--stats-only",
        action="store_true",
        help="Run statistical tests only; skip figure generation.",
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Generate figures only; skip statistical tests.",
    )
    args = parser.parse_args()

    print(f"Loading metrics from: {args.parquet}")
    df = pd.read_parquet(args.parquet)
    print(f"  {len(df):,} episode records loaded")

    if not args.figures_only:
        run_stats(df)

    if not args.stats_only:
        print(f"\n── Figure Generation ─────────────────────────────────────────")
        generate_all_figures(args.parquet, args.figures_dir)
        print(f"Figures written to: {args.figures_dir}")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()
