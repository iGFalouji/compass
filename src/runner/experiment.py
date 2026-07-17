"""Experiment CLI entrypoint.

Output hierarchy (see :mod:`runner.paths`):

    results/<subdir>/YYYYMMDD-HHMMSS/
        Ex_Sy_seedzzz/
            N{N:02d}_sigma{s}_mode{M}_ttl{t}/
                metrics/  videos/  tensorboard/  logs/
        figures/          (run-level paper plots; auto-generated)
        stats/            (run-level statistics CSV/LaTeX)
        metrics.parquet   (concatenated per-episode metrics)
        episodes.jsonl    (flat episode-level record)

Top-level ``<subdir>`` is one of ``experiments`` (default), ``smoke``,
``test_units`` and can be overridden with ``--subdir``.

Usage examples:

    # Run all scenarios in E1 and E5 with 12 workers and rendering
    python -m runner.experiment --only E1,E5 -j 12 --render
    
    # Run specific scenarios only
    python -m runner.experiment --only E1_S2,E3_S5,E5_BASELINE --render
    
    # Run all E1 scenarios on a single seed for debugging
    python -m runner.experiment --only E1 --seed 0 --no-render
    
    # Mixed format: specific scenarios from E1/E3 + all E5 scenarios
    python -m runner.experiment --only E1_S2,E3_BASELINE,E5 -j 10
    
    # Smoke test: one scenario, one condition, three seeds max
    python -m runner.experiment --only E1_S1 --n 10 --sigma 0 \
        --no-render --max-episodes 3 --subdir smoke
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

from runner.batch import run_batch
from runner.logger import ExperimentLogger
from runner.progress import ProgressTracker
from utils.config import load_config
from utils.seeds import build_episode_list, filter_episodes


_LOG = logging.getLogger("compass.runner")


def _parse_only_filter(only_arg: str) -> list[tuple[str, str | None]]:
    """Parse --only argument into list of (experiment, scenario) pairs.
    
    Supported formats:
    - "E1"                     -> [(E1, None)]                    # all scenarios in E1
    - "E1,E5"                  -> [(E1, None), (E5, None)]        # all scenarios in E1 and E5
    - "E1_S2"                  -> [(E1, S2)]                      # only S2 in E1
    - "E1_S2,E3_S5,E5"         -> [(E1, S2), (E3, S5), (E5, None)] # mixed format
    - "E1_BASELINE,E5_S9"      -> [(E1, BASELINE), (E5, S9)]      # with baseline
    
    Returns:
        List of (experiment, scenario) tuples. scenario=None means all scenarios.
        Empty list means no valid filters found.
    """
    if not only_arg:
        return []
    
    valid_ex = {"E1", "E2", "E3", "E4", "E5"}
    valid_sc = {"S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "BASELINE"}
    
    pairs: list[tuple[str, str | None]] = []
    tokens = [t.strip().upper() for t in only_arg.split(",")]
    
    for token in tokens:
        if not token:
            continue
            
        # Format: E1_S2 (experiment with specific scenario)
        if "_" in token:
            ex, scenario = token.split("_", 1)
            if ex in valid_ex and scenario in valid_sc:
                pairs.append((ex, scenario))
        # Format: E1 (experiment with all scenarios)
        elif token in valid_ex:
            pairs.append((token, None))
    
    return pairs


def _apply_only_filter(specs: list, pairs: list[tuple[str, str | None]]) -> list:
    """Filter episode specs by (experiment, scenario) pairs.
    
    Args:
        specs: List of EpisodeSpec objects
        pairs: List of (experiment, scenario) tuples from _parse_only_filter
        
    Returns:
        Filtered list of specs matching any of the pairs
    """
    if not pairs:
        return specs
    
    filtered = []
    for spec in specs:
        for exp, scenario in pairs:
            # Match experiment
            if spec.experiment != exp:
                continue
            # Match scenario (None means all scenarios for this experiment)
            if scenario is None or spec.scenario == scenario:
                filtered.append(spec)
                break  # Don't add the same spec multiple times
    
    return filtered


def _apply_runner_matrix(cfg, matrix_path: str | None) -> dict:
    """Apply runner-matrix YAML overrides into the loaded config in-place.

    Returns the raw matrix dict (for the CLI to read selection presets).
    """
    if matrix_path is None:
        return {}
    with open(matrix_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    runner_over = (raw.get("runner") or {})
    for key, value in runner_over.items():
        if hasattr(cfg.runner, key) and value is not None:
            setattr(cfg.runner, key, value)
    return raw


def _maybe_run_analysis(run_root: Path) -> None:
    """Auto-emit figures/ and stats/ for the run."""
    try:
        from analysis.figures import generate_all as figures_generate_all
    except Exception as exc:  # pragma: no cover
        _LOG.warning("[analysis] figures module unavailable: %s", exc)
        return
    metrics_parquet = run_root / "metrics.parquet"
    if not metrics_parquet.exists():
        _LOG.warning("[analysis] no metrics.parquet at %s — skipping figures", run_root)
        return
    figures_dir = run_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    try:
        figures_generate_all(metrics_parquet, figures_dir)
        _LOG.info("[analysis] figures → %s", figures_dir)
    except Exception as exc:  # pragma: no cover
        _LOG.warning("[analysis] figure generation failed: %s", exc)

    # Per-scenario plotly figures (IEEE single-column PDF + PNG) plus
    # aggregated-by-seed plots.  Defaults output to
    # <run_root>/plotly_figures/.  Use the standalone CLI
    # ``python -m runner.scenario_figures --output <path>`` to redirect
    # to a separate filesystem (e.g. /data-project/marine/compass/...).
    try:
        from runner.scenario_figures import generate_scenario_figures
        counts = generate_scenario_figures(
            metrics_parquet, run_root / "plotly_figures",
        )
        _LOG.info(
            "[analysis] plotly figures: %d scenario(s) + %d seed-aggregate(s)",
            counts.get("scenarios", 0), counts.get("seed_aggregates", 0),
        )
    except Exception as exc:  # pragma: no cover
        _LOG.warning("[analysis] plotly figure generation failed: %s", exc)

    try:
        from analysis.stats import main as stats_main  # noqa: F401
        import pandas as pd
        from runner.stats import bootstrap_ci
        stats_dir = run_root / "stats"
        stats_dir.mkdir(parents=True, exist_ok=True)
        df = pd.read_parquet(metrics_parquet)
        rows = []
        for metric in ["M1_NSR", "M2_PE_mean", "M3_ESR", "M17_PL_dec"]:
            if metric not in df.columns:
                continue
            vals = df[metric].dropna().to_numpy()
            if len(vals) == 0:
                continue
            lo, hi = bootstrap_ci(vals)
            rows.append({"metric": metric, "n": int(len(vals)),
                         "mean": float(vals.mean()), "ci_lo": lo, "ci_hi": hi})
        if rows:
            out_df = pd.DataFrame(rows)
            out_df.to_csv(stats_dir / "summary.csv", index=False)
            try:
                out_df.to_latex(stats_dir / "summary.tex", index=False)
            except Exception:
                pass
            _LOG.info("[analysis] stats → %s", stats_dir)
    except Exception as exc:  # pragma: no cover
        _LOG.warning("[analysis] stats emission failed: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml",
                        help="Path to experiment.yaml (simulation config).")
    parser.add_argument("--runner-matrix", default=None,
                        help="Optional path to configs/runner_matrix.yaml "
                             "(runner-level overrides + selection presets).")
    parser.add_argument("--output", default="results/",
                        help="Root results folder.  Final path is "
                             "<output>/<subdir>/<timestamp>/.")
    parser.add_argument("--subdir", default=None,
                        help="Top-level grouping under --output "
                             "(overrides runner.subdir).")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", default=None,
                        help="Filter experiments/scenarios. Examples: E1 (all E1 scenarios), "
                             "E1,E5 (all E1 and E5 scenarios), E1_S2 (only E1 S2), "
                             "E1_S2,E3_S5,E5 (mixed: specific scenarios + all E5).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Filter: single seed_index.")
    parser.add_argument("--n", type=int, default=None,
                        help="Filter: fleet size.")
    parser.add_argument("--sigma", type=float, default=None,
                        help="Filter: noise level sigma.")
    parser.add_argument("--render", dest="render", action="store_true",
                        help="Force video rendering on (overrides YAML).")
    parser.add_argument("--no-render", dest="render", action="store_false",
                        help="Force video rendering off (overrides YAML).")
    parser.set_defaults(render=None)
    parser.add_argument("--max-episodes", type=int, default=None,
                        help="Limit number of episodes (debug / smoke).")
    parser.add_argument("-j", "--n-workers", type=int, default=None,
                        help="Override worker count (highest precedence).")
    parser.add_argument("--log-level", default="INFO",
                        help="Python logging level (DEBUG, INFO, WARNING...).")
    parser.add_argument("--progress", dest="progress", action="store_true",
                        help="Attach a live progress dashboard (tqdm bar + "
                             "<run_root>/progress.txt snapshot).  Default: on.")
    parser.add_argument("--no-progress", dest="progress", action="store_false",
                        help="Disable the live progress dashboard.")
    parser.set_defaults(progress=True)
    parser.add_argument("--progress-refresh", type=float, default=2.0,
                        help="Seconds between snapshots of progress.txt "
                             "(default: 2.0).")
    parser.add_argument("--progress-stdout-every", type=float, default=60.0,
                        help="Seconds between stdout dashboard echoes. "
                             "0 disables stdout echo.  Default: 60.")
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

    specs = build_episode_list(cfg)
    
    # Apply --only filter first (can be mixed format like E1_S2,E3_S5,E5)
    only_pairs = _parse_only_filter(args.only)
    specs = _apply_only_filter(specs, only_pairs)
    
    # Apply other filters
    seed_indices = [args.seed] if args.seed is not None else None
    oracle_noises = [args.sigma] if args.sigma is not None else None
    specs = filter_episodes(
        specs,
        experiments=None,  # Already filtered by --only
        scenarios=None,    # Already filtered by --only
        seed_indices=seed_indices,
        sigmas=oracle_noises,
        fleet_sizes=[args.n] if args.n is not None else None,
    )

    if args.max_episodes is not None:
        specs = specs[: args.max_episodes]

    if args.dry_run:
        for spec in specs:
            print(spec.tag)
        print(f"[dry-run] conditions: {len(specs)}  workers: {effective_workers}")
        return

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_root = Path(args.output) / effective_subdir / ts
    run_root.mkdir(parents=True, exist_ok=True)

    _LOG.info(
        "[runner] episodes=%d workers=%d render=%s subdir=%s root=%s",
        len(specs), effective_workers, effective_render,
        effective_subdir, run_root,
    )

    if args.progress and specs:
        print(
            f"[progress] tail -F {run_root/'progress.txt'}   "
            f"or   watch -n 2 cat {run_root/'progress.txt'}",
            file=sys.stderr,
        )
        tracker = ProgressTracker(
            specs,
            run_root,
            refresh_s=args.progress_refresh,
            stdout_refresh_s=args.progress_stdout_every,
            enable_tqdm=True,
        )
        with tracker:
            results = run_batch(
                cfg_path, specs,
                n_workers=effective_workers,
                run_root=str(run_root),
                render=effective_render,
                progress=tracker,
            )
    else:
        results = run_batch(
            cfg_path, specs,
            n_workers=effective_workers,
            run_root=str(run_root),
            render=effective_render,
        )

    logger = ExperimentLogger(run_root)
    for i, result in enumerate(results):
        logger.log_episode(result, i)
    logger.close()

    _maybe_run_analysis(run_root)

    print(f"[done] run_root: {run_root}  "
          f"episodes: {len(results)}  render: {effective_render}  "
          f"workers: {effective_workers}")


if __name__ == "__main__":
    main()
