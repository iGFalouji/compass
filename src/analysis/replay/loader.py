"""Load one or many episode bundles from a results tree.

The loader joins four artefacts the runner writes per condition:

* ``metrics/episode_result.pkl`` — pickled :class:`runner.episode.EpisodeResult`
  (gives us the spec, grid mask, starts, goals, final belief/trust/rep).
* ``logs/episode.log``          — one JSON line per simulator step.
* ``logs/encounters.log``       — one JSON line per COLREG conflict.
* ``metrics/metrics.parquet``   — single-row per-episode metrics table.

An optional sibling ``logs/trajectory.npz`` cache is created on first
load; subsequent loads of the same condition skip JSONL parsing.
"""

from __future__ import annotations

import json
import logging
import pickle
import re
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from analysis.replay.bundle import (
    ACTION_SENTINEL,
    DIRECTION_INDEX,
    EncounterEvent,
    EpisodeBundle,
    STATUS_INDEX,
    Trajectory,
)

LOG = logging.getLogger("analysis.replay.loader")


# ── Low-level parsers ──────────────────────────────────────────────────────────

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                LOG.warning("skip malformed JSON %s:%d (%s)", path, line_no, exc)
    return out


def _direction_code(name: str | None) -> int:
    if name is None:
        return ACTION_SENTINEL
    return DIRECTION_INDEX.get(str(name), ACTION_SENTINEL)


def _status_code(name: str | None) -> int:
    if name is None:
        return STATUS_INDEX.get("active", 0)
    return STATUS_INDEX.get(str(name), STATUS_INDEX.get("active", 0))


def _build_trajectory(
    episode_log: list[dict[str, Any]],
    *,
    n_agents: int,
    starts: dict[int, tuple[int, int]],
    initial_headings: dict[int, str],
    termination_steps: dict[int, int],
    statuses_final: dict[int, str],
) -> Trajectory:
    """Convert parsed JSONL records + pkl context into typed numpy arrays.

    ``episode_log`` is a list of per-step snapshots written by
    :func:`runner.episode._step_snapshot`. The records start at
    ``step == 1``; step 0 (the reset state) is synthesised from
    ``starts`` + ``initial_headings``.
    """
    # Sort and deduplicate on step (defensive — logs should already be in order).
    records = sorted(episode_log, key=lambda r: int(r.get("step", 0)))
    last_step = int(records[-1]["step"]) if records else 0

    agent_ids = np.asarray(sorted(starts.keys()), dtype=np.int32)
    id_index = {int(aid): k for k, aid in enumerate(agent_ids.tolist())}
    n = agent_ids.shape[0]
    if n != n_agents:
        LOG.warning("n_agents mismatch: pkl=%d, starts=%d", n_agents, n)

    T1 = last_step + 1  # including step 0
    steps = np.arange(T1, dtype=np.int32)

    positions = np.zeros((n, T1, 2), dtype=np.int32)
    headings = np.full((n, T1), _direction_code("N"), dtype=np.int8)
    statuses = np.full((n, T1), STATUS_INDEX.get("active", 0), dtype=np.int8)
    planned = np.full((n, T1), ACTION_SENTINEL, dtype=np.int8)
    resolved = np.full((n, T1), ACTION_SENTINEL, dtype=np.int8)
    colreg_fired = np.zeros((n, T1), dtype=bool)
    planner_times_s = np.zeros((n, T1), dtype=np.float32)
    cum_messages = np.zeros(T1, dtype=np.int64)
    n_conflicts = np.zeros(T1, dtype=np.int32)

    # Step 0 from reset state
    for aid, (r, c) in starts.items():
        k = id_index[int(aid)]
        positions[k, 0] = (r, c)
        headings[k, 0] = _direction_code(initial_headings.get(int(aid), "N"))

    # Trust / reputation: populate lazily once the first record advertises them.
    trust: np.ndarray | None = None
    reputation: np.ndarray | None = None

    for rec in records:
        t = int(rec["step"])
        if t >= T1:
            continue  # safety
        agents_block = rec.get("agents", {})
        for aid_str, ar in agents_block.items():
            try:
                aid = int(aid_str)
            except (TypeError, ValueError):
                continue
            if aid not in id_index:
                continue
            k = id_index[aid]
            pos = ar.get("pos")
            if pos is not None and len(pos) == 2:
                positions[k, t] = (int(pos[0]), int(pos[1]))
            headings[k, t] = _direction_code(ar.get("heading"))
            statuses[k, t] = _status_code(ar.get("status"))
            planned[k, t] = _direction_code(ar.get("planner_u_star"))
            resolved[k, t] = _direction_code(ar.get("action"))
            colreg_fired[k, t] = bool(ar.get("colreg_fired", False))
            planner_times_s[k, t] = float(ar.get("planner_step_time_s", 0.0))

            # TM block (self excluded by runner; we re-insert diagonal=1.0).
            tm = ar.get("TM")
            if tm:
                if trust is None:
                    trust = np.full((n, n, T1), 0.5, dtype=np.float32)
                    for diag in range(n):
                        trust[diag, diag, :] = 1.0
                for j_str, val in tm.items():
                    try:
                        j = int(j_str)
                    except (TypeError, ValueError):
                        continue
                    if j in id_index:
                        trust[k, id_index[j], t] = float(val)

            # RP block (only present in Regime B).
            rp = ar.get("RP")
            if rp:
                if reputation is None:
                    reputation = np.full((n, n, T1), 0.5, dtype=np.float32)
                for j_str, val in rp.items():
                    try:
                        j = int(j_str)
                    except (TypeError, ValueError):
                        continue
                    if j in id_index:
                        reputation[k, id_index[j], t] = float(val)

        cum_messages[t] = int(rec.get("cum_messages", 0))
        n_conflicts[t] = int(rec.get("n_conflicts", 0))

    # Forward-fill position/heading/status past each agent's termination step
    # so that array slices remain meaningful for similarity computations.
    for aid, term_step in termination_steps.items():
        if aid not in id_index:
            continue
        k = id_index[int(aid)]
        if term_step is None:
            term_step = last_step
        ts = int(max(0, min(term_step, last_step)))
        final_status = _status_code(statuses_final.get(int(aid)))
        if ts < last_step:
            positions[k, ts + 1:] = positions[k, ts]
            headings[k, ts + 1:] = headings[k, ts]
            statuses[k, ts + 1:] = final_status
            planned[k, ts + 1:] = ACTION_SENTINEL
            resolved[k, ts + 1:] = ACTION_SENTINEL
            colreg_fired[k, ts + 1:] = False
            planner_times_s[k, ts + 1:] = 0.0

    return Trajectory(
        agent_ids=agent_ids,
        steps=steps,
        positions=positions,
        headings=headings,
        statuses=statuses,
        planned_actions=planned,
        resolved_actions=resolved,
        colreg_fired=colreg_fired,
        planner_times_s=planner_times_s,
        trust=trust,
        reputation=reputation,
        cum_messages=cum_messages,
        n_conflicts=n_conflicts,
    )


# ── Initial-heading reconstruction ─────────────────────────────────────────────

def _reconstruct_initial_headings(
    starts: dict[int, tuple[int, int]],
    goals: dict[int, tuple[int, int]],
) -> dict[int, str]:
    """Mirror :func:`env.agent._heading_toward_goal` so we don't import it.

    Kept in lock-step with the simulator; updating one requires updating
    the other (enforced by ``tests/analysis/test_replay_loader.py``).
    """
    import math

    _COMPASS_8 = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    out: dict[int, str] = {}
    for aid, (sr, sc) in starts.items():
        gr, gc = goals.get(aid, (sr, sc))
        dr = gr - sr
        dc = gc - sc
        if dr == 0 and dc == 0:
            out[aid] = "N"
            continue
        angle = math.atan2(-dr, dc)
        idx = round(angle / (math.pi / 4)) % 8
        out[aid] = _COMPASS_8[idx]
    return out


# ── Directory discovery ────────────────────────────────────────────────────────

_COND_RE = re.compile(
    r"^N(?P<n>\d+)_sigma(?P<sigma>[0-9.]+)_mode(?P<mode>[A-Za-z]+)_ttl(?P<ttl>\w+)$"
)
_EPISODE_RE = re.compile(
    r"^(?P<exp>E\d+)_(?P<scen>(?:S\d+|Baseline-E\d+))_seed(?P<seed>\d+)$"
)


def iter_condition_dirs(run_root: Path) -> Iterator[Path]:
    """Yield every condition directory under a run root, in sorted order."""
    root = Path(run_root)
    if not root.exists():
        return
    for ep_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if not _EPISODE_RE.match(ep_dir.name):
            continue
        for cond in sorted(p for p in ep_dir.iterdir() if p.is_dir()):
            if not _COND_RE.match(cond.name):
                continue
            yield cond


# ── Public loaders ─────────────────────────────────────────────────────────────

def _load_result_pkl(condition_dir: Path) -> Any:
    pkl_path = condition_dir / "metrics" / "episode_result.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"no episode_result.pkl under {condition_dir}")
    with pkl_path.open("rb") as fh:
        return pickle.load(fh)


def _load_metrics_row(condition_dir: Path) -> dict[str, Any]:
    parquet_path = condition_dir / "metrics" / "metrics.parquet"
    if not parquet_path.exists():
        return {}
    import pandas as pd  # local import so offline analysis works w/o pandas imports in hot path

    df = pd.read_parquet(parquet_path)
    if df.empty:
        return {}
    return df.iloc[0].to_dict()


def load_episode(
    condition_dir: Path | str,
    *,
    use_cache: bool = True,
    write_cache: bool = True,
) -> EpisodeBundle:
    """Load a single condition folder into an :class:`EpisodeBundle`.

    Parameters
    ----------
    condition_dir:
        Path such as ``.../E4_S7_seed020/N05_sigma0_modeSELF_ttl1``.
    use_cache:
        If ``True`` and ``logs/trajectory.npz`` exists, skip JSONL
        parsing and load the trajectory from the cache. Falls back to
        JSONL automatically if the cache is missing or corrupt.
    write_cache:
        If ``True``, write / refresh ``logs/trajectory.npz`` after a
        JSONL parse so subsequent loads are instant.
    """
    condition_dir = Path(condition_dir)
    if not condition_dir.is_dir():
        raise NotADirectoryError(condition_dir)

    result = _load_result_pkl(condition_dir)
    starts = {int(k): tuple(v) for k, v in result.starts.items()}
    goals = {int(k): tuple(v) for k, v in result.goals.items()}
    term_steps = {int(k): int(v) for k, v in result.termination_steps.items()}
    statuses_final = {int(k): str(v) for k, v in result.statuses.items()}
    mask = np.asarray(result.grid_obstacle_mask) if result.grid_obstacle_mask is not None else None

    cache_path = condition_dir / "logs" / "trajectory.npz"
    trajectory: Trajectory | None = None
    if use_cache and cache_path.exists():
        try:
            trajectory = Trajectory.from_npz(cache_path)
        except Exception as exc:  # pragma: no cover - cache corruption path
            LOG.warning("ignoring corrupt cache %s (%s)", cache_path, exc)
            trajectory = None

    if trajectory is None:
        log_path = condition_dir / "logs" / "episode.log"
        episode_log = _read_jsonl(log_path)
        initial_headings = _reconstruct_initial_headings(starts, goals)
        trajectory = _build_trajectory(
            episode_log,
            n_agents=result.n_agents,
            starts=starts,
            initial_headings=initial_headings,
            termination_steps=term_steps,
            statuses_final=statuses_final,
        )
        if write_cache:
            try:
                trajectory.to_npz(cache_path)
            except OSError as exc:  # pragma: no cover - read-only FS path
                LOG.warning("could not write cache %s (%s)", cache_path, exc)

    encounter_log = _read_jsonl(condition_dir / "logs" / "encounters.log")
    encounters = [EncounterEvent.from_log_record(r) for r in encounter_log]
    metrics = _load_metrics_row(condition_dir)

    # Contract check: positions[:, 0] must equal starts.
    for aid_k, aid in enumerate(trajectory.agent_ids.tolist()):
        expected = starts.get(int(aid))
        if expected is None:
            continue
        p0 = tuple(int(x) for x in trajectory.positions[aid_k, 0])
        if p0 != expected:
            LOG.warning(
                "loader contract: positions[%d, 0]=%s != starts[%d]=%s",
                aid, p0, aid, expected,
            )

    return EpisodeBundle(
        spec=result.spec,
        condition_dir=condition_dir,
        grid_obstacle_mask=mask if mask is not None else np.zeros((0, 0), dtype=np.int8),
        starts=starts,
        goals=goals,
        trajectory=trajectory,
        encounters=encounters,
        metrics=metrics,
        result_pkl=result,
    )


def load_run(
    run_root: Path | str,
    *,
    experiments: Sequence[str] | None = None,
    scenarios: Sequence[str] | None = None,
    seed_indices: Sequence[int] | None = None,
    fleet_sizes: Sequence[int] | None = None,
    sigmas: Sequence[float] | None = None,
    modes: Sequence[str] | None = None,
    ttls: Sequence[int] | None = None,
    use_cache: bool = True,
) -> Iterator[EpisodeBundle]:
    """Generator over condition bundles matching the given filters.

    All filters are combined with AND semantics. ``None`` means *any*.
    Mode ``"CBS"`` matches oracle runs (``spec.architecture == "cbs"``).
    """
    for cond in iter_condition_dirs(Path(run_root)):
        try:
            bundle = load_episode(cond, use_cache=use_cache)
        except (FileNotFoundError, OSError, pickle.UnpicklingError) as exc:
            LOG.warning("skip %s (%s)", cond, exc)
            continue
        s = bundle.spec
        if experiments is not None and s.experiment not in experiments:
            continue
        if scenarios is not None and s.scenario not in scenarios:
            continue
        if seed_indices is not None and s.seed_index not in seed_indices:
            continue
        if fleet_sizes is not None and s.fleet_size not in fleet_sizes:
            continue
        if sigmas is not None and float(s.sigma) not in {float(x) for x in sigmas}:
            continue
        if modes is not None and bundle.mode not in modes:
            continue
        if ttls is not None and s.ttl_payload not in ttls:
            continue
        yield bundle


def _sigma_tag(value: float) -> str:
    """Mirror :func:`runner.paths._sigma_tag` without importing it."""
    iv = int(value)
    return f"sigma{iv}" if float(iv) == float(value) else f"sigma{value}"


def _condition_dir(
    run_root: Path,
    *,
    experiment: str,
    scenario: str,
    seed_index: int,
    fleet_size: int,
    sigma: float,
    mode: str,
    ttl: int,
) -> Path:
    """Compute the canonical condition folder for a given (spec, mode) tuple.

    Matches :func:`runner.paths.episode_folder_name` +
    :func:`runner.paths.condition_folder_name`; CBS uses ``ttlNA``.
    """
    ep = f"{experiment}_{scenario}_seed{seed_index:03d}"
    if mode.upper() == "CBS":
        cond = f"N{fleet_size:02d}_{_sigma_tag(float(sigma))}_modeCBS_ttlNA"
    else:
        cond = f"N{fleet_size:02d}_{_sigma_tag(float(sigma))}_mode{mode}_ttl{int(ttl)}"
    return Path(run_root) / ep / cond


def load_group(
    run_root: Path | str,
    *,
    experiment: str,
    scenario: str,
    seed_index: int,
    fleet_size: int,
    sigma: float,
    ttl: int,
    modes: Sequence[str] = ("SELF", "UMEAN", "TRUST"),
    use_cache: bool = True,
) -> dict[str, EpisodeBundle]:
    """Load all ``modes`` for a single ``(experiment, scenario, seed)`` tuple.

    Computes the canonical condition path per mode and loads it directly
    — **does not** walk the results tree. ``O(|modes|)`` file operations
    regardless of run size.

    Returns ``{mode: EpisodeBundle}`` in the order given by ``modes``.
    Missing modes are skipped with a warning rather than raising.
    """
    out: dict[str, EpisodeBundle] = {}
    run_root = Path(run_root)
    for m in modes:
        cond = _condition_dir(
            run_root,
            experiment=experiment,
            scenario=scenario,
            seed_index=seed_index,
            fleet_size=fleet_size,
            sigma=sigma,
            mode=m,
            ttl=ttl,
        )
        if not (cond / "metrics" / "episode_result.pkl").exists():
            LOG.warning(
                "missing mode %s for %s_%s_seed%03d N%02d sigma%s ttl%d (%s)",
                m, experiment, scenario, seed_index, fleet_size, sigma, ttl, cond,
            )
            continue
        try:
            out[m] = load_episode(cond, use_cache=use_cache)
        except Exception as exc:  # pragma: no cover
            LOG.warning("failed to load %s (%s)", cond, exc)
    return out
