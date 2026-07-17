"""Discover all processable episode condition directories.

A *condition directory* is a leaf folder of the form::

    {raw_dir}/{episode_folder}/{condition_folder}/

where::

    episode_folder   matches  ^(?P<exp>E[0-9]+)_(?P<scen>(?:S[0-9]+|Baseline-E[0-9]+))_seed(?P<seed_idx>[0-9]+)$
    condition_folder matches  ^N(?P<n>[0-9]+)_sigma(?P<sigma>[0-9.]+)_mode(?P<mode>[A-Za-z]+)_ttl(?P<ttl>[a-zA-Z0-9]+)$

A condition is *processable* when ``metrics/episode_result.pkl`` exists.
Conditions that only have ``logs/episode.log`` but no pkl are orphans and
are reported but excluded from the task list.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterator, List

logger = logging.getLogger(__name__)

# ── Regex patterns (mirror analysis.replay.loader) ────────────────────────────
_EPISODE_RE = re.compile(
    r"^(?P<exp>E\d+)_(?P<scen>(?:S\d+|Baseline-E\d+))_seed(?P<seed_idx>\d+)$"
)
_COND_RE = re.compile(
    # mode can contain underscores (e.g. SELF_OCCLUDED); use non-greedy
    # [A-Za-z_]+? so the match stops at the first _ttl boundary.
    r"^N(?P<n>\d+)_sigma(?P<sigma>[0-9.]+)_mode(?P<mode>[A-Za-z_]+?)_ttl(?P<ttl>\w+)$"
)


def _iter_condition_dirs(raw_dir: Path) -> Iterator[tuple[Path, str]]:
    """Yield ``(condition_dir, experiment)`` for every valid condition folder."""
    for ep_dir in sorted(raw_dir.iterdir()):
        if not ep_dir.is_dir():
            continue
        m_ep = _EPISODE_RE.match(ep_dir.name)
        if m_ep is None:
            continue
        experiment = m_ep.group("exp")
        for cond_dir in sorted(ep_dir.iterdir()):
            if not cond_dir.is_dir():
                continue
            if _COND_RE.match(cond_dir.name) is None:
                continue
            yield cond_dir, experiment


def scan_condition_dirs(
    raw_dir: str | Path,
    include_experiments: list[str] | None = None,
) -> tuple[List[dict], List[Path]]:
    """Return ``(tasks, orphans)`` for all condition directories under *raw_dir*.

    Parameters
    ----------
    raw_dir:
        Root directory containing episode/condition sub-directories.
    include_experiments:
        If given, only conditions belonging to these experiments are included
        (e.g. ``["E1", "E3"]``).  ``None`` means include all.

    Returns
    -------
    tasks:
        List of dicts with keys ``condition_dir`` (str) and ``experiment`` (str).
        Each task represents one processable episode (pkl present).
    orphans:
        Condition directories that have ``episode.log`` but no pkl.
    """
    raw_dir = Path(raw_dir)
    tasks: List[dict] = []
    orphans: List[Path] = []

    exp_filter = set(include_experiments) if include_experiments else None

    for cond_dir, experiment in _iter_condition_dirs(raw_dir):
        if exp_filter is not None and experiment not in exp_filter:
            continue

        pkl_path = cond_dir / "metrics" / "episode_result.pkl"
        log_path = cond_dir / "logs" / "episode.log"

        if pkl_path.exists():
            tasks.append({"condition_dir": str(cond_dir), "experiment": experiment})
        elif log_path.exists():
            orphans.append(cond_dir)
            logger.warning("Orphan (log without pkl): %s", cond_dir)

    return tasks, orphans
