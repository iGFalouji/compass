"""Post-hoc statistics entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from runner.stats import bootstrap_ci


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--output", default="stats/")
    args = parser.parse_args()

    results_dir = Path(args.results)
    metrics = pd.read_parquet(results_dir / "metrics.parquet")
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for metric in ["M1_NSR", "M2_PE_mean", "M3_ESR", "M17_PL_dec"]:
        vals = metrics[metric].dropna().to_numpy()
        if len(vals) == 0:
            continue
        lo, hi = bootstrap_ci(vals)
        rows.append({"metric": metric, "mean": float(vals.mean()), "ci_lo": lo, "ci_hi": hi})

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(out_dir / "stats_results.csv", index=False)
    stats_df.to_latex(out_dir / "stats_results.tex", index=False)
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
