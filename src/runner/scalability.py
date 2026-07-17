"""Scalability batch for planning latency (M17).

Writes the same paper hierarchy as :mod:`runner.experiment` plus an
aggregated ``scalability_results.parquet`` at the run root.
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from runner.batch import run_batch
from runner.experiment import _apply_runner_matrix
from utils.config import load_config
from utils.seeds import EpisodeSpec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--runner-matrix", default=None)
    parser.add_argument("--output", default="results/")
    parser.add_argument("--subdir", default=None)
    parser.add_argument("--render", dest="render", action="store_true")
    parser.add_argument("--no-render", dest="render", action="store_false")
    parser.set_defaults(render=None)
    parser.add_argument("-j", "--n-workers", type=int, default=None,
                        help="Override worker count (highest precedence).")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )
    cfg_path = args.config
    cfg = load_config(cfg_path)
    _apply_runner_matrix(cfg, args.runner_matrix)
    effective_workers = cfg.runner.resolve_workers(cli_override=args.n_workers)
    effective_render = cfg.runner.render if args.render is None else args.render
    effective_subdir = args.subdir or cfg.runner.subdir
    seeds = list(range(cfg.experiment.seeds_per_condition))

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.output) / effective_subdir / f"scalability-{ts}"
    run_root.mkdir(parents=True, exist_ok=True)
    logging.getLogger("compass.scalability").info(
        "[scalability] seeds=%d workers=%d render=%s root=%s",
        len(seeds), effective_workers, effective_render, run_root,
    )

    records: list[dict] = []
    for n in (5, 20, 50):
        for seed in seeds:
            dec_spec = EpisodeSpec(
                architecture="decentralised",
                experiment="E1", scenario="S1", regime="B",
                aggregation="TRUST", ttl_payload=1,
                fleet_size=n, sigma=0.0, oracle_noise=0.0,
                seed_index=seed, seed=seed,
                sigma_assignment="sample",
            )
            cbs_spec = EpisodeSpec(
                architecture="cbs",
                experiment="E1", scenario="Baseline-E1", regime="--",
                aggregation="CBS", ttl_payload=0,
                fleet_size=n, sigma=0.0, oracle_noise=0.0,
                seed_index=seed, seed=seed,
                sigma_assignment="fixed",
            )
            dec_result = run_batch(
                cfg_path, [dec_spec], n_workers=1,
                run_root=str(run_root), render=effective_render,
            )[0]
            cbs_result = run_batch(
                cfg_path, [cbs_spec], n_workers=1,
                run_root=str(run_root), render=effective_render,
            )[0]
            records.append({
                "N": n,
                "seed": seed,
                "PL_dec": dec_result.pl_dec_s,
                "PL_CBS": cbs_result.pl_cbs_s,
                "PLR": (
                    cbs_result.pl_cbs_s / dec_result.pl_dec_s
                    if cbs_result.pl_cbs_s
                    and dec_result.pl_dec_s > 0
                    and not cbs_result.cbs_infeasible
                    else None
                ),
                "CBS_infeasible": cbs_result.cbs_infeasible,
            })

    df = pd.DataFrame(records)
    df.to_parquet(run_root / "scalability_results.parquet", index=False)
    print(f"[done] {run_root / 'scalability_results.parquet'}")


if __name__ == "__main__":
    main()
