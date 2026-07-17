"""Offline metric recomputation from serialized episode snapshots.

For each ``metrics/episode_result.pkl`` found below ``--run-root`` (or
``--episode-dir``), re-run :func:`metrics.compute_all_metrics` and
overwrite the corresponding ``metrics.parquet``.  This lets us edit
metric definitions after the fact and regenerate all per-episode
tables without re-running the (expensive) simulator.

Usage
-----

::

    poetry run python -m runner.recompute_metrics \
        --run-root results/experiments/20260423_165000

    # Single-episode recompute
    poetry run python -m runner.recompute_metrics \
        --episode-dir results/experiments/20260423_165000/E1/.../seed_00
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path


LOG = logging.getLogger("runner.recompute_metrics")


def _recompute_one(metrics_dir: Path) -> bool:
    pkl = metrics_dir / "episode_result.pkl"
    if not pkl.exists():
        LOG.debug("skip %s (no episode_result.pkl)", metrics_dir)
        return False
    import pandas as pd

    from metrics import compute_all_metrics

    with pkl.open("rb") as fh:
        result = pickle.load(fh)

    row = compute_all_metrics(result)
    row["tag"] = result.spec.tag
    row["seed"] = result.spec.seed
    out = metrics_dir / "metrics.parquet"
    pd.DataFrame([row]).to_parquet(out, index=False)
    LOG.info("rewrote %s", out)
    return True


def _walk(root: Path) -> list[Path]:
    return sorted(p.parent for p in root.rglob("metrics/episode_result.pkl"))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Offline metric recomputation")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-root", type=Path,
                   help="recompute every episode under this run directory")
    g.add_argument("--episode-dir", type=Path,
                   help="recompute a single episode's metrics")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    if args.episode_dir is not None:
        metrics_dir = args.episode_dir / "metrics"
        if not metrics_dir.exists():
            LOG.error("no metrics/ under %s", args.episode_dir)
            return 2
        return 0 if _recompute_one(metrics_dir) else 1

    if not args.run_root.exists():
        LOG.error("run root does not exist: %s", args.run_root)
        return 2
    dirs = _walk(args.run_root)
    if not dirs:
        LOG.error("no episode_result.pkl files found under %s", args.run_root)
        return 1
    LOG.info("recomputing %d episode(s)", len(dirs))
    ok = sum(1 for d in dirs if _recompute_one(d))
    LOG.info("rewrote %d / %d", ok, len(dirs))
    return 0 if ok == len(dirs) else 1


if __name__ == "__main__":
    sys.exit(main())
