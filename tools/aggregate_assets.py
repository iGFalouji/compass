#!/usr/bin/env python3
"""Aggregate all COMPASS raw episode results into analysis-ready Parquet tables and NPZ tensors.

Output layout (under ``aggregated_dir/``)::

    episodes.parquet          — one row per condition  (≈ 9 195 rows)
    steps_E1.parquet          ┐
    steps_E2.parquet          │ one row per (episode × step × agent)
    steps_E3.parquet          │ partitioned by experiment
    steps_E4.parquet          │
    steps_E5.parquet          ┘
    encounters.parquet        — one row per COLREG encounter event
    agent_meta.parquet        — one row per (episode × agent)
    tensors/{tag}.npz         — belief, trust, reputation arrays per episode

Usage
-----
    python tools/aggregate_assets.py --config configs/aggregation_config.yaml

Dry-run (scan only, no writes)::

    python tools/aggregate_assets.py --config configs/aggregation_config.yaml --dry-run

Override workers or experiments::

    python tools/aggregate_assets.py --config configs/aggregation_config.yaml \\
        --workers 4 --experiments E1 E3

Resume / re-run (skip episodes whose tensor already exists)::

    python tools/aggregate_assets.py --config configs/aggregation_config.yaml --skip-existing
"""

from __future__ import annotations

import argparse
import datetime
import logging
import multiprocessing as mp
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

# Ensure src/ is importable regardless of where the script is launched from.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from analysis.aggregation.config import AggregationConfig  # noqa: E402
from analysis.aggregation.scan import scan_condition_dirs  # noqa: E402
from analysis.aggregation.worker import init_worker, process_episode  # noqa: E402
from analysis.aggregation.writers import AggregationWriters  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(it, **kw):  # type: ignore[misc]
        return it


# ── Progress snapshot (mirrors runner/progress.py pattern) ───────────────────

def _bar(done: int, total: int, width: int = 24) -> str:
    if total <= 0:
        return f"[{'·' * width}]   n/a"
    done = max(0, min(done, total))
    filled = int(round(width * done / total))
    pct = 100.0 * done / total
    return f"[{'█' * filled}{'·' * (width - filled)}] {pct:5.1f}%"


def _fmt_dur(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m{s:02d}s"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class _AggProgress:
    """Background thread that writes ``aggregated_dir/progress.txt`` every 2 s.

    Monitor from another pane::

        tail -F <aggregated_dir>/progress.txt
        # or
        watch -n 2 cat <aggregated_dir>/progress.txt
    """

    def __init__(
        self,
        total: int,
        skipped: int,
        aggregated_dir: Path,
        experiments: list[str],
        tasks: list[dict],
        refresh_s: float = 2.0,
    ) -> None:
        self.total = total
        self.skipped = skipped
        self.aggregated_dir = Path(aggregated_dir)
        self.snapshot_path = self.aggregated_dir / "progress.txt"
        self.refresh_s = refresh_s
        self.experiments = experiments

        # per-experiment totals
        self._exp_total: Counter = Counter(t["experiment"] for t in tasks)
        self._exp_done: Counter = Counter()
        self._exp_error: Counter = Counter()

        self._done = 0
        self._error = 0
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def __enter__(self) -> "_AggProgress":
        self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._write()  # final snapshot

    def record(self, experiment: str, ok: bool) -> None:
        with self._lock:
            self._done += 1
            self._exp_done[experiment] += 1
            if not ok:
                self._error += 1
                self._exp_error[experiment] += 1

    def _loop(self) -> None:
        while not self._stop.wait(self.refresh_s):
            self._write()

    def _write(self) -> None:
        with self._lock:
            done = self._done
            error = self._error
            exp_done = dict(self._exp_done)
            exp_error = dict(self._exp_error)

        elapsed = time.time() - self._started_at
        rate = done / max(elapsed, 1e-6)
        remaining = max(0, self.total - done)
        eta = remaining / max(rate, 1e-6)
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        lines = [
            f"[{ts}]  COMPASS Aggregation Progress",
            "─" * 60,
            f"Overall  {_bar(done + self.skipped, self.total + self.skipped)}"
            f"  {done}/{self.total} processed"
            f"  (+{self.skipped} skipped)",
            f"Rate     {rate:.1f} ep/s   Elapsed {_fmt_dur(elapsed)}"
            f"   ETA {_fmt_dur(eta)}",
            f"Errors   {error}",
            "",
            "Per-experiment:",
        ]
        for exp in sorted(self.experiments):
            t = self._exp_total.get(exp, 0)
            d = exp_done.get(exp, 0)
            e = exp_error.get(exp, 0)
            err_tag = f"  [{e} err]" if e else ""
            lines.append(f"  {exp}  {_bar(d, t, 18)}  {d:4d}/{t:4d}{err_tag}")

        lines += [
            "",
            f"Monitor:  tail -F {self.snapshot_path}",
        ]

        text = "\n".join(lines) + "\n"
        tmp = self.snapshot_path.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(self.snapshot_path)


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
        level=level,
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Aggregate COMPASS raw episode results → Parquet + NPZ.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="Path to aggregation_config.yaml",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan raw_dir and print task counts, then exit without writing.",
    )
    p.add_argument(
        "--experiments",
        nargs="+",
        metavar="EX",
        default=None,
        help="Override experiments to process (e.g. --experiments E1 E3).",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        metavar="N",
        help="Override number of parallel worker processes.",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip episodes whose tensor NPZ already exists in aggregated_dir/tensors/.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return p.parse_args()


def _filter_existing(tasks: list[dict], tensors_dir: Path) -> tuple[list[dict], int]:
    """Remove tasks whose tensor NPZ already exists.  Returns (remaining, n_skipped)."""
    remaining = []
    skipped = 0
    for task in tasks:
        # Derive tag from condition_dir path components:
        # .../E1_S1_seed000/N10_sigma0_modeSELF_ttl1  → E1_S1_seed000_N10_sigma0_modeSELF_ttl1
        cond = Path(task["condition_dir"])
        derived_tag = f"{cond.parent.name}_{cond.name}"
        if (tensors_dir / f"{derived_tag}.npz").exists():
            skipped += 1
        else:
            remaining.append(task)
    return remaining, skipped


def main() -> int:
    args = _parse_args()
    _setup_logging(args.verbose)
    log = logging.getLogger(__name__)

    # ── Load config ────────────────────────────────────────────────────────────
    cfg = AggregationConfig.from_yaml(args.config)

    if args.experiments:
        cfg.experiments = args.experiments
    if args.workers is not None:
        cfg.workers.n_workers = args.workers
    if cfg.workers.n_workers == 0:
        cfg.workers.n_workers = max(1, (os.cpu_count() or 2) // 2)

    log.info("Raw dir      : %s", cfg.source.raw_dir)
    log.info("Aggregated   : %s", cfg.destination.aggregated_dir)
    log.info("Experiments  : %s", cfg.experiments)
    log.info("Workers      : %d", cfg.workers.n_workers)

    # ── Scan ───────────────────────────────────────────────────────────────────
    log.info("Scanning raw directory …")
    t0 = time.perf_counter()
    tasks, orphans = scan_condition_dirs(cfg.source.raw_dir, cfg.experiments)
    log.info(
        "Scan complete in %.1fs  →  %d tasks, %d orphans",
        time.perf_counter() - t0,
        len(tasks),
        len(orphans),
    )

    if orphans:
        log.warning("%d orphan condition dirs (episode.log without pkl):", len(orphans))
        for o in orphans[:5]:
            log.warning("  %s", o)
        if len(orphans) > 5:
            log.warning("  … and %d more", len(orphans) - 5)

    n_skipped = 0
    if args.skip_existing:
        tensors_dir = Path(cfg.destination.aggregated_dir) / "tensors"
        tasks, n_skipped = _filter_existing(tasks, tensors_dir)
        log.info("Skip-existing: skipped %d, remaining %d", n_skipped, len(tasks))

    if args.dry_run:
        log.info("Dry-run mode — no files written.")
        _print_task_summary(tasks)
        return 0

    if not tasks:
        log.info("No tasks to process — exiting.")
        return 0

    # ── Run ────────────────────────────────────────────────────────────────────
    compass_config_path = str(cfg.compass.config)
    aggregated_dir = str(cfg.destination.aggregated_dir)

    n_workers = cfg.workers.n_workers
    log.info("Processing %d episodes with %d workers …", len(tasks), n_workers)
    n_skipped_for_progress = n_skipped if args.skip_existing else 0
    log.info(
        "[progress] tail -F %s/progress.txt   "
        "or   watch -n 2 cat %s/progress.txt",
        aggregated_dir,
        aggregated_dir,
    )
    t_run = time.perf_counter()

    with AggregationWriters(
        aggregated_dir=aggregated_dir,
        experiments=cfg.experiments,
        write_episodes=cfg.outputs.episodes,
        write_steps=cfg.outputs.steps,
        write_encounters=cfg.outputs.encounters,
        write_agent_meta=cfg.outputs.agent_meta,
        step_flush_every=cfg.workers.step_flush_every,
    ) as writers, _AggProgress(
        total=len(tasks),
        skipped=n_skipped_for_progress,
        aggregated_dir=Path(aggregated_dir),
        experiments=cfg.experiments,
        tasks=tasks,
    ) as progress:
        if n_workers == 1:
            # Single-process mode — useful for debugging
            init_worker(compass_config_path, aggregated_dir)
            for task in tqdm(tasks, desc="Episodes", unit="ep"):
                result = process_episode(task)
                writers.consume(result)
                progress.record(task["experiment"], result["status"] == "ok")
        else:
            pool_ctx = mp.get_context("fork")
            with pool_ctx.Pool(
                processes=n_workers,
                initializer=init_worker,
                initargs=(compass_config_path, aggregated_dir),
            ) as pool:
                for result in tqdm(
                    pool.imap_unordered(process_episode, tasks, chunksize=4),
                    total=len(tasks),
                    desc="Episodes",
                    unit="ep",
                ):
                    writers.consume(result)
                    progress.record(result.get("experiment", ""), result["status"] == "ok")

    elapsed = time.perf_counter() - t_run
    log.info("Done in %.1fs (%.2f ep/s)", elapsed, len(tasks) / max(elapsed, 1e-6))
    log.info("\n%s", writers.summary())

    if writers.n_error > 0:
        log.warning("%d episodes failed — check logs above.", writers.n_error)
        return 1
    return 0


def _print_task_summary(tasks: list[dict]) -> None:
    counts: Counter = Counter(t["experiment"] for t in tasks)
    print("\nTask breakdown by experiment:")
    for exp in sorted(counts):
        print(f"  {exp}: {counts[exp]} conditions")
    print(f"  TOTAL: {len(tasks)} conditions")


if __name__ == "__main__":
    sys.exit(main())
