"""Single-episode runner.

Runs one :class:`CompassEnv` episode to termination and, if an output
``run_root`` is provided, materialises the full paper layout
(``metrics/``, ``videos/``, ``tensorboard/``, ``logs/``) in the
condition folder returned by :func:`runner.paths.episode_dirs`.

Artefacts produced when ``run_root`` is supplied
------------------------------------------------

* ``logs/episode.log``    — JSON Lines, one object per simulation step
* ``logs/encounters.log`` — JSON Lines, one object per COLREG conflict
* ``tensorboard/``        — per-step scalars (nav/coop/trust/planner tags)
* ``metrics/metrics.parquet`` — single-row table of episode metrics
* ``videos/episode.mp4``  — rendered MP4  (only when ``render=True``)
* ``videos/trail_final.png`` — matplotlib trail overlay (``render=True``)
"""

from __future__ import annotations

import json
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, TextIO

import numpy as np

from env.custom_environment import CompassEnv
from planner.colreg.encounter import (
    classify_rule, distance_cells, is_on_starboard,
    is_overtaker, relative_heading_deg,
)
from runner.paths import EpisodeDirs, episode_dirs
from utils.config import CompassConfig, AgentStatus
from utils.seeds import EpisodeSpec


@dataclass
class EpisodeResult:
    """Raw trajectory outputs from one episode."""
    spec: EpisodeSpec
    n_agents: int
    paths: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    statuses: dict[int, str] = field(default_factory=dict)
    termination_steps: dict[int, int] = field(default_factory=dict)
    goals: dict[int, tuple[int, int]] = field(default_factory=dict)
    starts: dict[int, tuple[int, int]] = field(default_factory=dict)
    n_reversals: dict[int, int] = field(default_factory=dict)
    belief_maps_final: dict[int, dict] = field(default_factory=dict)
    trust_maps_final: dict[int, dict] = field(default_factory=dict)
    reputation_maps_final: dict[int, dict] = field(default_factory=dict)
    total_steps: int = 0
    total_messages: int = 0
    grid_obstacle_mask: Any = None  # numpy array
    pl_dec_s: float = 0.0
    pl_cbs_s: float | None = None
    cbs_infeasible: bool = False
    output_dir: str | None = None


def _open_jsonl(path: Path) -> TextIO:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("w", encoding="utf-8")


def _tb_writer(dir_: Path):
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception:  # pragma: no cover - torch optional in some envs
        return None
    dir_.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(dir_))


def _step_snapshot(env: CompassEnv) -> dict:
    """Build per-step JSON record for ``episode.log``."""
    agents_rec: dict[str, dict] = {}
    planner_times_step: list[float] = []
    for a in env.all_agents:
        pt = a.planner_times[-1] if a.planner_times else 0.0
        planner_times_step.append(float(pt))
        agents_rec[str(a.agent_id)] = {
            "pos": list(a.position),
            "heading": a.heading,
            "status": a.status.value if hasattr(a.status, "value") else str(a.status),
            "action": env.last_resolved_actions.get(a.agent_id),
            "planner_u_star": env.last_planned_actions.get(a.agent_id),
            "planner_step_time_s": float(pt),
            "colreg_fired": env.last_resolved_actions.get(a.agent_id)
                            != env.last_planned_actions.get(a.agent_id),
            "TM": {str(k): float(v) for k, v in a.trust_map.items() if k != a.agent_id},
        }
        if hasattr(a, "reputation_map") and a.reputation_map:
            agents_rec[str(a.agent_id)]["RP"] = {
                str(k): float(v) for k, v in a.reputation_map.items()
            }
    n_active = sum(1 for a in env.all_agents if a.is_active)
    n_success = sum(
        1 for a in env.all_agents
        if (a.status.value if hasattr(a.status, "value") else str(a.status)) == "success"
    )
    return {
        "step": env.step_count,
        "agents": agents_rec,
        "fleet_n_active": n_active,
        "fleet_n_success": n_success,
        "cum_messages": env.total_messages,
        "planner_step_time_mean_s": float(np.mean(planner_times_step)) if planner_times_step else 0.0,
        "n_conflicts": len(env.last_conflict_pairs),
    }


def _encounter_records(env: CompassEnv) -> list[dict]:
    """Build per-event JSON records for ``encounters.log`` from this step."""
    if not env.last_conflict_pairs:
        return []
    by_id = {a.agent_id: a for a in env.all_agents}
    recs: list[dict] = []
    for aid_a, aid_b in env.last_conflict_pairs:
        a = by_id.get(aid_a)
        b = by_id.get(aid_b)
        if a is None or b is None:
            continue
        rule = classify_rule(a, b)
        if rule == "overtaking":
            give_way = aid_a if is_overtaker(a, b) else aid_b
        elif rule == "head_on":
            give_way = min(aid_a, aid_b)
        elif rule == "crossing":
            give_way = aid_a if is_on_starboard(a, b) else aid_b
        else:
            give_way = min(aid_a, aid_b)
        recs.append({
            "step": env.step_count,
            "agent_i": aid_a,
            "agent_j": aid_b,
            "pos_i": list(a.position),
            "pos_j": list(b.position),
            "heading_i": a.heading,
            "heading_j": b.heading,
            "rel_heading_deg": float(relative_heading_deg(a, b)),
            "distance": float(distance_cells(a, b)),
            "colreg_rule": rule,
            "give_way": give_way,
            "original_action": env.last_planned_actions.get(give_way),
            "executed_action": env.last_resolved_actions.get(give_way),
        })
    return recs


def _write_trail_png(result: EpisodeResult, out_path: Path) -> None:
    """Simple matplotlib trail overlay (fallback when Pygame renderer off)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except Exception:
        return
    mask = result.grid_obstacle_mask
    if mask is None:
        return
    n = mask.shape[0]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_facecolor("#f4f4f4")
    for r in range(n):
        for c in range(n):
            if mask[r, c] != 0:
                ax.add_patch(mpatches.Rectangle(
                    (c - 0.5, r - 0.5), 1.0, 1.0,
                    linewidth=0, facecolor="#444444",
                ))
    cmap = plt.get_cmap("tab20")
    for idx, aid in enumerate(sorted(result.paths.keys())):
        path = result.paths[aid]
        if not path:
            continue
        xs = [p[1] for p in path]
        ys = [p[0] for p in path]
        col = cmap(idx % 20)
        ax.plot(xs, ys, "-", color=col, linewidth=1.4, alpha=0.85,
                label=f"A{aid} ({result.statuses.get(aid, '?')})")
        ax.plot(xs[0], ys[0], "^", color=col, markersize=8,
                markeredgecolor="white")
        gr, gc = result.goals[aid]
        ax.plot(gc, gr, "*", color=col, markersize=11,
                markeredgecolor="white")
    ax.set_title(f"{result.spec.tag}  |  steps={result.total_steps}")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.8)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_episode(
    cfg: CompassConfig,
    spec: EpisodeSpec,
    run_root: str | None = None,
    render: bool = False,
) -> EpisodeResult:
    """Run one episode; optionally materialise the full paper layout."""
    env = CompassEnv(cfg, spec)
    env.reset()

    result = EpisodeResult(spec=spec, n_agents=len(env.all_agents))
    for agent in env.all_agents:
        result.starts[agent.agent_id] = agent.position
        result.goals[agent.agent_id] = agent.goal
        result.paths[agent.agent_id] = [agent.position]

    dirs: Optional[EpisodeDirs] = None
    ep_log: Optional[TextIO] = None
    enc_log: Optional[TextIO] = None
    tb = None
    renderer = None
    if run_root is not None:
        dirs = episode_dirs(run_root, spec, create=True)
        result.output_dir = str(dirs.condition)
        ep_log = _open_jsonl(dirs.logs / "episode.log")
        enc_log = _open_jsonl(dirs.logs / "encounters.log")
        tb = _tb_writer(dirs.tensorboard)
        if render:
            try:
                from sim.renderer import CompassRenderer
                renderer = CompassRenderer(
                    grid_size=env.grid_size,
                    output_path=str(dirs.videos / "episode.mp4"),
                    save_video=True,
                    show=False,
                )
                renderer.set_metadata({
                    "experiment": spec.experiment,
                    "scenario": spec.scenario,
                    "regime": spec.regime,
                    "aggregation": spec.aggregation,
                    "ttl_payload": spec.ttl_payload,
                    "fleet_size": spec.fleet_size,
                    "sigma": spec.sigma,
                    "oracle_noise": spec.oracle_noise,
                    "seed_index": spec.seed_index,
                    "seed": spec.seed,
                    "datetime_start": _dt_start.isoformat(),
                })
            except Exception:
                renderer = None

    _dt_start = datetime.now()
    try:
        while not env.is_done and env.step_count < env.horizon:
            env.step(actions=None)
            for agent in env.all_agents:
                result.paths[agent.agent_id].append(agent.position)

            if ep_log is not None:
                rec = _step_snapshot(env)
                ep_log.write(json.dumps(rec, default=str) + "\n")
                if tb is not None:
                    tb.add_scalar("nav/n_active", rec["fleet_n_active"], env.step_count)
                    tb.add_scalar("nav/n_success", rec["fleet_n_success"], env.step_count)
                    tb.add_scalar("planner/sa_step_time_mean",
                                  rec["planner_step_time_mean_s"], env.step_count)
                    tb.add_scalar("planner/colreg_events_step",
                                  rec["n_conflicts"], env.step_count)
                    tb.add_scalar("comm/cum_messages",
                                  rec["cum_messages"], env.step_count)
            if enc_log is not None:
                for ev in _encounter_records(env):
                    enc_log.write(json.dumps(ev, default=str) + "\n")
            if renderer is not None:
                try:
                    renderer.render_frame(env)
                except Exception:
                    pass
    finally:
        if renderer is not None:
            try:
                renderer.close()
            except Exception:
                pass
        if ep_log is not None:
            ep_log.close()
        if enc_log is not None:
            enc_log.close()
        if tb is not None:
            try:
                tb.close()
            except Exception:
                pass

    _dt_end = datetime.now()
    result.total_steps = env.step_count
    result.total_messages = env.total_messages
    result.grid_obstacle_mask = env.get_grid().cells.copy()
    result.pl_dec_s = float(sum(sum(a.planner_times) for a in env.all_agents))
    if getattr(env, "is_oracle", False):
        result.pl_cbs_s = float(getattr(env, "oracle_planning_time_s", 0.0))
        result.cbs_infeasible = bool(getattr(env, "oracle_infeasible", False))

    for agent in env.all_agents:
        result.statuses[agent.agent_id] = agent.status.value
        result.termination_steps[agent.agent_id] = (
            agent.termination_step if agent.termination_step else env.step_count
        )
        result.n_reversals[agent.agent_id] = agent.n_reversals
        result.belief_maps_final[agent.agent_id] = dict(agent.belief_map)
        result.trust_maps_final[agent.agent_id] = dict(agent.trust_map)
        rep = getattr(agent, "reputation_map", None) or {}
        result.reputation_maps_final[agent.agent_id] = dict(rep)

    if dirs is not None:
        if render or not (dirs.videos / "episode.mp4").exists():
            _write_trail_png(result, dirs.videos / "trail_final.png")
        _write_episode_json(spec, result, dirs.videos / "episode.json",
                            _dt_start, _dt_end)
        _write_episode_metrics(result, dirs.metrics / "metrics.parquet",
                                _dt_start, _dt_end)
        if renderer is None and not (dirs.videos / "trail_final.png").exists():
            _write_trail_png(result, dirs.videos / "trail_final.png")

    return result


def _write_episode_json(
    spec: "EpisodeSpec",
    result: "EpisodeResult",
    out_path: Path,
    dt_start: datetime,
    dt_end: datetime,
) -> None:
    """Write (or patch) ``videos/episode.json`` with datetime_start/datetime_end.

    If the renderer already wrote the file (render=True), the two fields are
    merged in.  If the file does not exist yet (render=False), a minimal
    sidecar is created so the aggregation worker can always find it.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        with out_path.open() as fh:
            data = json.load(fh)
    else:
        data = {
            "experiment":  spec.experiment,
            "scenario":    spec.scenario,
            "regime":      spec.regime,
            "aggregation": spec.aggregation,
            "ttl_payload": spec.ttl_payload,
            "fleet_size":  spec.fleet_size,
            "sigma":       spec.sigma,
            "oracle_noise": spec.oracle_noise,
            "seed_index":  spec.seed_index,
            "seed":        spec.seed,
            "total_frames": result.total_steps,
        }
    data["datetime_start"] = dt_start.isoformat()
    data["datetime_end"]   = dt_end.isoformat()
    out_path.write_text(json.dumps(data, indent=2, default=str))


def _write_episode_metrics(
    result: EpisodeResult,
    out_path: Path,
    dt_start: datetime | None = None,
    dt_end: datetime | None = None,
) -> None:
    """Persist the single-row metrics.parquet for this episode.

    Also dumps ``episode_result.pkl`` next to ``metrics.parquet`` so
    that metrics can be recomputed offline from this snapshot without
    re-running the simulator (see ``src/runner/recompute_metrics.py``).
    """
    import pickle

    import pandas as pd

    from metrics import compute_all_metrics  # late import to avoid cycles

    metrics = compute_all_metrics(result)
    metrics["tag"] = result.spec.tag
    metrics["seed"] = result.spec.seed
    if dt_start is not None:
        metrics["datetime_start"] = dt_start.isoformat()
    if dt_end is not None:
        metrics["datetime_end"] = dt_end.isoformat()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_parquet(out_path, index=False)
    with (out_path.parent / "episode_result.pkl").open("wb") as fh:
        pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
