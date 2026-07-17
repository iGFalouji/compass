"""Hierarchical progress tracking for experiment batch runs.

The runner may dispatch thousands of episodes across ``mp.Pool`` workers
with no visible progress.  That is fine for one-off CI runs but terrible
for multi-hour tmux sessions where the operator needs to know *right now*
how far the sweep has got.

This module provides :class:`ProgressTracker`, a thread-safe aggregator
that:

* renders a :mod:`tqdm` total bar on stderr (one line, unit="ep");
* writes an atomic multi-line dashboard snapshot to
  ``<run_root>/progress.txt`` every ``refresh_s`` seconds so
  ``tail -F progress.txt`` or ``watch -n 2 cat progress.txt`` from
  another pane stays responsive;
* optionally echoes the dashboard to stdout every
  ``stdout_refresh_s`` seconds (default 60 s) for the tmux pane the
  runner is printing into; and
* hierarchises the view into:
    1. overall bar
    2. per-experiment  (E1, E2, ...)
    3. per-scenario    (E1_S1, E1_S2, ... and the CBS baselines)
    4. per 25-seed bucket ``(experiment, scenario, N, σ, mode, ttl)`` —
       these are the units over which seeds are replicated, so each
       bucket's bar shows "seeds done / bucket_size". Only
       *partially-running* buckets are shown to keep the dashboard
       terminal-friendly.
    5. currently-running episodes with elapsed wall-clock;
    6. most recent failures (with the repr of the exception).

All axis membership is derived from the already-filtered
``list[EpisodeSpec]`` passed to the tracker, so nothing is hardcoded:
running ``--only E1_S2 --seed 7 --n 20`` reduces the dashboard to the
relevant slice automatically.

Workers send events through a ``multiprocessing.Manager().Queue()``;
the queue handle is attached to every pool worker via ``initializer``
(see ``runner.batch``).  The drainer thread in the parent process
updates the tracker from the queue and refreshes the tqdm bar + the
snapshot file on a dedicated background timer.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

from utils.seeds import EpisodeSpec


# ── Event tuples emitted by workers ──────────────────────────────────────────
# We keep them as plain tuples so they survive pickling over mp.Queue cleanly.
#
#     ("start", tag:str, t:float)
#     ("done",  tag:str, t:float)
#     ("fail",  tag:str, t:float, repr_of_exception:str)

EVENT_START = "start"
EVENT_DONE = "done"
EVENT_FAIL = "fail"

STATE_PENDING = "pending"
STATE_RUNNING = "running"
STATE_SUCCESS = "success"
STATE_FAILED = "failed"


@dataclass
class EpisodeStatus:
    state: str = STATE_PENDING
    started_at: float | None = None
    ended_at: float | None = None
    error: str | None = None

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.ended_at if self.ended_at is not None else time.time()
        return max(0.0, end - self.started_at)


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


def _bucket_key(spec: EpisodeSpec) -> tuple[str, str, int, float, str, int]:
    """25-seed bucket: everything but seed_index."""
    return (
        spec.experiment,
        spec.scenario,
        int(spec.fleet_size),
        float(spec.sigma),
        str(spec.aggregation),
        int(spec.ttl_payload),
    )


def _bucket_label(key: tuple[str, str, int, float, str, int]) -> str:
    ex, sc, n, sig, mode, ttl = key
    ttl_tag = "NA" if (mode == "CBS" or ttl <= 0) else str(ttl)
    return f"{ex}_{sc}  N{n:02d} σ={sig:g} mode={mode} ttl={ttl_tag}"


class ProgressTracker:
    """Thread-safe aggregator of episode status events.

    Parameters
    ----------
    specs
        The fully-filtered list of episode specs that will be executed.
    run_root
        The run's root directory; ``progress.txt`` is written here.
    refresh_s
        File-snapshot cadence.  Cheap IO (atomic rename) so 1–2 s is fine.
    stdout_refresh_s
        Dashboard-to-stdout cadence.  Default 60 s to avoid log flooding.
    enable_tqdm
        Whether to attach a tqdm bar on stderr.  The bar is auto-disabled
        when stderr is not a TTY so piped logs stay readable.
    max_running
        Cap on "Running" lines in the dashboard (default 20).
    max_buckets
        Cap on "Active buckets" lines (default 25).
    """

    def __init__(
        self,
        specs: Sequence[EpisodeSpec],
        run_root: Path | str,
        *,
        refresh_s: float = 2.0,
        stdout_refresh_s: float = 60.0,
        enable_tqdm: bool = True,
        max_running: int = 20,
        max_buckets: int = 25,
    ) -> None:
        self.specs: list[EpisodeSpec] = list(specs)
        self.run_root = Path(run_root)
        self.snapshot_path = self.run_root / "progress.txt"
        self.refresh_s = float(refresh_s)
        self.stdout_refresh_s = float(stdout_refresh_s)
        self.max_running = int(max_running)
        self.max_buckets = int(max_buckets)

        self.status: dict[str, EpisodeStatus] = {
            s.tag: EpisodeStatus() for s in self.specs
        }
        self._spec_by_tag: dict[str, EpisodeSpec] = {s.tag: s for s in self.specs}

        # Cached groupings so we don't rebuild every tick.
        self._tags_by_experiment: dict[str, list[str]] = defaultdict(list)
        self._tags_by_scenario: dict[tuple[str, str], list[str]] = defaultdict(list)
        self._tags_by_bucket: dict[
            tuple[str, str, int, float, str, int], list[str]
        ] = defaultdict(list)
        for spec in self.specs:
            self._tags_by_experiment[spec.experiment].append(spec.tag)
            self._tags_by_scenario[(spec.experiment, spec.scenario)].append(spec.tag)
            self._tags_by_bucket[_bucket_key(spec)].append(spec.tag)

        self._experiments = sorted(self._tags_by_experiment.keys())
        self._scenarios = sorted(self._tags_by_scenario.keys())

        self._lock = threading.Lock()
        self._done = 0
        self._failed = 0
        self._started_at = time.time()
        self._last_stdout_snapshot_at = 0.0
        self._last_recent_failures: list[tuple[str, str]] = []

        self._bar = None
        self._enable_tqdm = bool(enable_tqdm)

        self._stop = threading.Event()
        self._snapshot_thread: Optional[threading.Thread] = None

    # ── Context-manager lifecycle ─────────────────────────────────────────────

    def __enter__(self) -> "ProgressTracker":
        if self._enable_tqdm:
            try:
                from tqdm import tqdm

                self._bar = tqdm(
                    total=len(self.specs),
                    desc="episodes",
                    unit="ep",
                    smoothing=0.1,
                    mininterval=0.5,
                    dynamic_ncols=True,
                    file=sys.stderr,
                    disable=not sys.stderr.isatty(),
                    leave=True,
                )
            except Exception:
                self._bar = None

        self._write_snapshot(final=False)
        self._snapshot_thread = threading.Thread(
            target=self._snapshot_loop, name="progress-snapshot", daemon=True
        )
        self._snapshot_thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._stop.set()
        if self._snapshot_thread is not None:
            self._snapshot_thread.join(timeout=self.refresh_s * 2 + 1.0)
        self._write_snapshot(final=True)
        if self._bar is not None:
            try:
                self._bar.close()
            except Exception:
                pass

    # ── Event ingestion ───────────────────────────────────────────────────────

    def on_event(self, event: tuple) -> None:
        """Apply a worker-emitted event tuple.

        Accepted shapes::

            ("start", tag, t)
            ("done",  tag, t)
            ("fail",  tag, t, repr(exc))
        """
        if not event or not isinstance(event, tuple):
            return
        kind = event[0]
        tag = event[1] if len(event) > 1 else None
        t = float(event[2]) if len(event) > 2 else time.time()
        if tag is None or tag not in self.status:
            return

        with self._lock:
            st = self.status[tag]
            if kind == EVENT_START:
                st.state = STATE_RUNNING
                st.started_at = t
                st.ended_at = None
                st.error = None
            elif kind == EVENT_DONE:
                if st.state == STATE_SUCCESS:
                    return
                st.state = STATE_SUCCESS
                if st.started_at is None:
                    st.started_at = t
                st.ended_at = t
                self._done += 1
                if self._bar is not None:
                    try:
                        self._bar.update(1)
                        self._update_bar_postfix_unlocked()
                    except Exception:
                        pass
            elif kind == EVENT_FAIL:
                if st.state == STATE_FAILED:
                    return
                err = event[3] if len(event) > 3 else "unknown"
                st.state = STATE_FAILED
                if st.started_at is None:
                    st.started_at = t
                st.ended_at = t
                st.error = str(err)[:200]
                self._failed += 1
                self._last_recent_failures.append((tag, st.error or "?"))
                self._last_recent_failures = self._last_recent_failures[-20:]
                if self._bar is not None:
                    try:
                        self._bar.update(1)
                        self._update_bar_postfix_unlocked()
                    except Exception:
                        pass

    def _update_bar_postfix_unlocked(self) -> None:
        if self._bar is None:
            return
        running = sum(
            1 for s in self.status.values() if s.state == STATE_RUNNING
        )
        self._bar.set_postfix_str(
            f"ok={self._done} fail={self._failed} run={running}",
            refresh=False,
        )

    # ── Dashboard rendering ──────────────────────────────────────────────────

    def _snapshot_loop(self) -> None:
        while not self._stop.is_set():
            self._write_snapshot(final=False)
            now = time.time()
            if (
                self.stdout_refresh_s > 0
                and now - self._last_stdout_snapshot_at >= self.stdout_refresh_s
            ):
                self._emit_stdout_snapshot()
                self._last_stdout_snapshot_at = now
            if self._stop.wait(self.refresh_s):
                return

    def _emit_stdout_snapshot(self) -> None:
        with self._lock:
            lines = self._format_dashboard(final=False)
        sys.stdout.write("\n".join(lines) + "\n")
        sys.stdout.flush()

    def _write_snapshot(self, *, final: bool) -> None:
        with self._lock:
            lines = self._format_dashboard(final=final)
        try:
            self.snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.snapshot_path.with_suffix(".tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(tmp, self.snapshot_path)
        except Exception:
            pass

    def _format_dashboard(self, *, final: bool) -> list[str]:
        now = time.time()
        elapsed = now - self._started_at
        total = len(self.specs)
        done = self._done
        failed = self._failed
        running = sum(1 for s in self.status.values() if s.state == STATE_RUNNING)
        pending = total - done - failed - running
        closed = done + failed
        rate = closed / elapsed if elapsed > 0 else 0.0
        remaining = total - closed
        eta = remaining / rate if rate > 0 else 0.0

        lines: list[str] = []
        header = "FINAL" if final else "LIVE"
        lines.append(
            f"COMPASS progress [{header}] — {self.run_root}"
        )
        lines.append(
            f"updated={time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))}"
            f"  elapsed={_fmt_dur(elapsed)}  eta={_fmt_dur(eta)}"
            f"  rate={rate:.2f} ep/s"
        )
        lines.append(
            f"Overall    {_bar(closed, total)}  done={done}/{total}  "
            f"fail={failed}  run={running}  pend={pending}"
        )
        lines.append("")

        # ── by experiment ────────────────────────────────────────────────────
        lines.append("By experiment:")
        for ex in self._experiments:
            tags = self._tags_by_experiment[ex]
            d, f, r = self._counts(tags)
            lines.append(
                f"  {ex:<4}  {_bar(d + f, len(tags))}  "
                f"done={d}/{len(tags)}  fail={f}  run={r}"
            )

        # ── by scenario (E×_S×, includes Baseline-E×) ────────────────────────
        lines.append("")
        lines.append("By scenario:")
        for (ex, sc) in self._scenarios:
            tags = self._tags_by_scenario[(ex, sc)]
            d, f, r = self._counts(tags)
            label = f"{ex}_{sc}"
            lines.append(
                f"  {label:<22}  {_bar(d + f, len(tags))}  "
                f"done={d}/{len(tags)}  fail={f}  run={r}"
            )

        # ── active (= partially-complete) 25-seed buckets ───────────────────
        active_buckets = []
        for key, tags in self._tags_by_bucket.items():
            d, f, r = self._counts(tags)
            if (d + f) == 0 and r == 0:
                continue            # purely pending
            if (d + f) == len(tags):
                continue            # fully complete (shown via parents)
            active_buckets.append((key, tags, d, f, r))
        active_buckets.sort(key=lambda kv: (
            -sum(1 for t in kv[1] if self.status[t].state == STATE_RUNNING),
            -(kv[2] + kv[3]),
        ))
        if active_buckets:
            lines.append("")
            bucket_size = len(active_buckets[0][1]) if active_buckets else 0
            lines.append(
                f"Active seed-buckets (showing top {min(len(active_buckets), self.max_buckets)}"
                f" of {len(active_buckets)}; each bucket = {bucket_size} seeds):"
            )
            for key, tags, d, f, r in active_buckets[: self.max_buckets]:
                lines.append(
                    f"  {_bucket_label(key):<48}  {_bar(d + f, len(tags), width=15)}"
                    f"  {d:>3}✓ {f:>2}✗ {r:>2}⟳ / {len(tags)}"
                )

        # ── currently running episodes ───────────────────────────────────────
        live = [(t, s) for t, s in self.status.items() if s.state == STATE_RUNNING]
        if live:
            live.sort(key=lambda kv: kv[1].started_at or 0.0)
            lines.append("")
            lines.append(f"Running now ({len(live)}):")
            for tag, st in live[: self.max_running]:
                lines.append(
                    f"  {tag:<74}  {_fmt_dur(now - (st.started_at or now))}"
                )
            if len(live) > self.max_running:
                lines.append(f"  ... {len(live) - self.max_running} more")

        # ── recent failures ──────────────────────────────────────────────────
        if self._last_recent_failures:
            lines.append("")
            lines.append(f"Recent failures ({len(self._last_recent_failures)}):")
            for tag, err in self._last_recent_failures[-10:]:
                lines.append(f"  {tag}: {err}")

        return lines

    def _counts(self, tags: Iterable[str]) -> tuple[int, int, int]:
        d = f = r = 0
        for t in tags:
            state = self.status[t].state
            if state == STATE_SUCCESS:
                d += 1
            elif state == STATE_FAILED:
                f += 1
            elif state == STATE_RUNNING:
                r += 1
        return d, f, r


# ── Drainer thread used by runner.batch ──────────────────────────────────────

def drain_queue_into(
    tracker: ProgressTracker,
    queue,  # multiprocessing.managers.BaseProxy wrapping a Queue
    stop_event: threading.Event,
    *,
    poll_timeout_s: float = 0.5,
) -> None:
    """Background loop: pull events off *queue* and feed them into *tracker*.

    Designed to run in a daemon thread in the parent process.  Exits when
    ``stop_event`` is set *and* the queue drains, or when a ``None``
    sentinel arrives.
    """
    while True:
        try:
            ev = queue.get(timeout=poll_timeout_s)
        except Exception:
            if stop_event.is_set():
                return
            continue
        if ev is None:
            return
        tracker.on_event(ev)


__all__ = [
    "EVENT_DONE",
    "EVENT_FAIL",
    "EVENT_START",
    "EpisodeStatus",
    "ProgressTracker",
    "STATE_FAILED",
    "STATE_PENDING",
    "STATE_RUNNING",
    "STATE_SUCCESS",
    "drain_queue_into",
]
