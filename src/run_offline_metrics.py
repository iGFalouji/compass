"""CLI entry point for the COMPASS offline metrics pipeline.

Usage
-----
From the repo root (venv activated)::

    python src/run_offline_metrics.py
    python src/run_offline_metrics.py --config configs/offline_metrics.yaml
    python src/run_offline_metrics.py --dry-run
    python src/run_offline_metrics.py --config configs/offline_metrics.yaml \\
        --output experiments --tag my_run_label

Arguments
---------
--config PATH
    Offline metrics YAML config (default: configs/offline_metrics.yaml).
--output DIR
    Override destination.results_dir from the config.
--tag STR
    Override the auto-generated run tag (timestamp).
--dry-run
    Run all computation stages but do not write output files.
-v / --verbose
    Increase log verbosity to DEBUG.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml


def _patch_config(config_path: Path, output: str | None, tag: str | None) -> Path:
    """Apply CLI overrides to the config, write a temp file, return its path."""
    import tempfile

    with config_path.open() as fh:
        cfg = yaml.safe_load(fh)

    if output:
        cfg.setdefault("destination", {})["results_dir"] = output
    if tag:
        cfg.setdefault("destination", {})["run_tag"] = tag

    if output is None and tag is None:
        return config_path  # no overrides — use config as-is

    tmp = tempfile.NamedTemporaryFile(
        delete=False, suffix=".yaml", mode="w", dir=config_path.parent
    )
    yaml.dump(cfg, tmp)
    tmp.flush()
    return Path(tmp.name)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="COMPASS offline metrics pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("configs/offline_metrics.yaml"),
        help="Path to offline_metrics.yaml (default: configs/offline_metrics.yaml)",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="Override destination.results_dir from config",
    )
    p.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Override run tag (default: auto timestamp)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Run all stages but skip writing output files",
    )
    p.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable DEBUG logging",
    )
    args = p.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    )

    if not args.config.exists():
        logging.error("Config not found: %s", args.config)
        return 2

    effective_config = _patch_config(args.config, args.output, args.tag)

    # Import here so PYTHONPATH only needs src/ on it
    from analysis.offline.runner import run

    out_dir = run(config_path=effective_config, dry_run=args.dry_run)

    if effective_config != args.config:
        effective_config.unlink(missing_ok=True)

    print(f"\nOutput: {out_dir}")
    print(f"Monitor progress:  tail -F {out_dir}/progress.txt")
    print(f"Results parquet:   {out_dir}/metrics_offline.parquet")
    print(f"Report:            {out_dir}/report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
