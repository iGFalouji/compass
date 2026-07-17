"""Parallel batch runner for the full multi-experiment matrix from YAML.

Each worker loads the configuration freshly (pickle-safe) and delegates
to :func:`runner.episode.run_episode`, which materialises the paper
layout in ``run_root`` (see :mod:`runner.paths`) when a path is given.

Progress tracking
-----------------
When a :class:`runner.progress.ProgressTracker` is supplied, worker
processes push ``("start"|"done"|"fail", tag, t[, err])`` events through
an ``mp.Manager().Queue()``; a drainer thread in the parent forwards
them to the tracker which refreshes the tqdm bar and writes
``progress.txt`` in the run root.  This is the mechanism behind the
"what's done, what's running, what's failed" dashboard documented in
``runner.progress``.
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import time
from functools import partial
from typing import Optional

from runner.episode import run_episode, EpisodeResult
from runner.progress import (
    EVENT_DONE,
    EVENT_FAIL,
    EVENT_START,
    ProgressTracker,
    drain_queue_into,
)
from utils.config import load_config
from utils.seeds import EpisodeSpec, build_episode_list


# Module-level handle populated by the worker pool initialiser.  Keeping
# it global (rather than closing over it) is the cleanest way to use
# ``mp.Pool(..., initializer=..., initargs=...)``; the alternative of
# passing the queue through ``partial`` breaks pickling on some
# platforms.
_WORKER_PROGRESS_Q = None


def _init_worker(progress_q) -> None:
    global _WORKER_PROGRESS_Q
    _WORKER_PROGRESS_Q = progress_q


def _emit(event: tuple) -> None:
    q = _WORKER_PROGRESS_Q
    if q is None:
        return
    try:
        q.put(event)
    except Exception:
        pass


def _run_one(
    spec: EpisodeSpec,
    cfg_path: str,
    run_root: str | None,
    render: bool,
) -> EpisodeResult:
    """Worker function: load config fresh (pickle-safe) and run episode.

    Emits ``start`` / ``done`` / ``fail`` events on the shared progress
    queue when one has been wired in via :func:`_init_worker`.
    """
    _emit((EVENT_START, spec.tag, time.time()))
    try:
        cfg = load_config(cfg_path)
        result = run_episode(cfg, spec, run_root=run_root, render=render)
    except BaseException as exc:
        _emit((EVENT_FAIL, spec.tag, time.time(), repr(exc)))
        raise
    _emit((EVENT_DONE, spec.tag, time.time()))
    return result


def run_batch(
    cfg_path: str,
    specs: Optional[list[EpisodeSpec]] = None,
    n_workers: Optional[int] = None,
    max_episodes: Optional[int] = None,
    run_root: str | None = None,
    render: bool = False,
    progress: Optional[ProgressTracker] = None,
) -> list[EpisodeResult]:
    """Run a batch of episodes in parallel.

    Parameters
    ----------
    cfg_path
        Path to ``experiment.yaml``.
    specs
        Episode specifications.  If ``None``, the full matrix is built
        via :func:`utils.seeds.build_episode_list`.
    n_workers
        Number of parallel workers (default: ``config.runner.n_workers``).
    max_episodes
        Cap on the number of episodes (debug / smoke).
    run_root
        Top-level directory for per-episode artefacts (paper layout).
    render
        Render MP4 videos into ``videos/episode.mp4``.
    progress
        Optional :class:`ProgressTracker` to receive live status
        updates.  When provided it must already be entered
        (``with tracker: ...``) so its tqdm bar and snapshot thread
        are active.
    """
    cfg = load_config(cfg_path)

    if specs is None:
        specs = build_episode_list(cfg)

    if max_episodes is not None:
        specs = specs[:max_episodes]

    if n_workers is None:
        n_workers = cfg.runner.n_workers
    assert n_workers is not None, "n_workers must be resolved at this point"

    worker_fn = partial(
        _run_one, cfg_path=cfg_path, run_root=run_root, render=render
    )

    # ── Single-process path ──────────────────────────────────────────────────
    # Keep this branch simple: no manager, no queue, the tracker is driven
    # directly from the main thread.  This keeps CI-style one-episode runs
    # free of any mp overhead.
    if n_workers <= 1:
        results: list[EpisodeResult] = []
        for spec in specs:
            if progress is not None:
                progress.on_event((EVENT_START, spec.tag, time.time()))
            try:
                r = worker_fn(spec)
            except BaseException as exc:
                if progress is not None:
                    progress.on_event(
                        (EVENT_FAIL, spec.tag, time.time(), repr(exc))
                    )
                raise
            results.append(r)
            if progress is not None:
                progress.on_event((EVENT_DONE, spec.tag, time.time()))
        return results

    # ── Multi-process path with a Manager queue for progress events ─────────
    if progress is None:
        # No progress requested → plain pool.map.  Preserves previous
        # runner semantics (order of specs == order of results).
        with mp.Pool(processes=n_workers) as pool:
            return pool.map(worker_fn, specs)

    manager = mp.Manager()
    event_q = manager.Queue()
    stop_drain = threading.Event()
    drainer = threading.Thread(
        target=drain_queue_into,
        args=(progress, event_q, stop_drain),
        name="progress-drainer",
        daemon=True,
    )
    drainer.start()

    try:
        with mp.Pool(
            processes=n_workers,
            initializer=_init_worker,
            initargs=(event_q,),
        ) as pool:
            # ``map`` blocks until every worker returns so the whole
            # sweep finishes before we drop below.  That's fine for
            # tqdm because the workers keep pushing events through the
            # queue as they complete.
            results = pool.map(worker_fn, specs)
    finally:
        # Tell the drainer to stop: first enqueue a sentinel so a
        # blocked ``queue.get`` wakes immediately, then set the flag.
        try:
            event_q.put(None)
        except Exception:
            pass
        stop_drain.set()
        drainer.join(timeout=5.0)
        try:
            manager.shutdown()
        except Exception:
            pass

    return results
