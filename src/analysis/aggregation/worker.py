"""Per-episode aggregation worker.

This module is designed to run as a ``multiprocessing.Pool`` worker.
It is intentionally free of pettingzoo / gymnasium side-effects on import:
``env.grid.Grid`` is imported inside :func:`reconstruct_scenario` which uses
a local import, so the gymnasium import chain is never triggered at the
module level.

Module-level globals set by :func:`init_worker` (called via
``Pool(initializer=init_worker, initargs=...)``)::

    _COMPASS_CFG   — CompassConfig loaded once per worker process
    _AGG_DIR       — Path to the aggregated output root

Public API
----------
:func:`init_worker(compass_config_path, aggregated_dir)`
    Pool initializer.
:func:`process_episode(task_dict)`
    Process one condition directory and return a result dict.
"""

from __future__ import annotations

import json
import logging
import pickle
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Per-process globals set by init_worker ─────────────────────────────────────
_COMPASS_CFG: Any = None   # CompassConfig
_AGG_DIR: Path | None = None

_GRID_SIZE = 50  # fixed grid size for all COMPASS experiments


def init_worker(compass_config_path: str, aggregated_dir: str) -> None:
    """Initialise per-process globals.  Called once per worker by Pool."""
    global _COMPASS_CFG, _AGG_DIR
    from utils.config import load_config  # noqa: F401 — PYTHONPATH must include src/
    _COMPASS_CFG = load_config(compass_config_path)
    _AGG_DIR = Path(aggregated_dir)
    _AGG_DIR.mkdir(parents=True, exist_ok=True)
    (_AGG_DIR / "tensors").mkdir(parents=True, exist_ok=True)


# ── Helper: densify belief_maps_final ─────────────────────────────────────────

def _densify_belief(belief_maps: dict, n_agents: int, g: int = _GRID_SIZE) -> np.ndarray:
    """Convert sparse ``{agent_id: {(r,c): float}}`` to dense ``(N, G, G)`` float32."""
    arr = np.zeros((n_agents, g, g), dtype=np.float32)
    for aid, cell_map in belief_maps.items():
        a = int(aid)
        if a >= n_agents:
            continue
        if isinstance(cell_map, dict):
            for (r, c), v in cell_map.items():
                if 0 <= r < g and 0 <= c < g:
                    arr[a, r, c] = float(v)
        elif hasattr(cell_map, "shape"):
            # Already a dense array (future-proofing)
            rows, cols = min(cell_map.shape[0], g), min(cell_map.shape[1], g)
            arr[a, :rows, :cols] = cell_map[:rows, :cols]
    return arr


def _densify_trust(trust_maps: dict, n_agents: int) -> np.ndarray:
    """Convert ``{agent_id: {peer_id: float}}`` to ``(N, N)`` float32.

    Self-trust (diagonal) is set to 1.0 because trust_maps excludes self.
    """
    arr = np.full((n_agents, n_agents), np.nan, dtype=np.float32)
    for aid, peers in trust_maps.items():
        a = int(aid)
        if a >= n_agents:
            continue
        for peer, val in peers.items():
            j = int(peer)
            if j < n_agents:
                arr[a, j] = float(val)
        arr[a, a] = 1.0  # self-trust always 1
    return arr


def _densify_reputation(rep_maps: dict, n_agents: int) -> np.ndarray:
    """Convert ``{agent_id: {peer_id: float}}`` to ``(N, N)`` float32.

    Reputation maps include self (stored as-is from the log).
    """
    arr = np.full((n_agents, n_agents), np.nan, dtype=np.float32)
    for aid, peers in rep_maps.items():
        a = int(aid)
        if a >= n_agents:
            continue
        if isinstance(peers, dict):
            for peer, val in peers.items():
                j = int(peer)
                if j < n_agents:
                    arr[a, j] = float(val)
    return arr


# ── Main worker function ───────────────────────────────────────────────────────

def process_episode(task_dict: dict) -> dict:
    """Process one condition directory.

    Parameters
    ----------
    task_dict:
        ``{'condition_dir': str, 'experiment': str}``

    Returns
    -------
    dict with keys:
        ``episode``     — dict (one row for episodes.parquet)
        ``steps``       — list[dict] (rows for steps_E{N}.parquet)
        ``encounters``  — list[dict] (rows for encounters.parquet)
        ``agent_meta``  — list[dict] (rows for agent_meta.parquet)
        ``experiment``  — str (experiment label for routing steps)
        ``tag``         — str (episode tag = FK across all tables)
        ``status``      — ``"ok"`` | ``"error"``
        ``error``       — None or error string
    """
    condition_dir = Path(task_dict["condition_dir"])
    experiment = task_dict["experiment"]

    empty_result: dict = {
        "episode": {},
        "steps": [],
        "encounters": [],
        "agent_meta": [],
        "experiment": experiment,
        "tag": "",
        "status": "error",
        "error": None,
    }

    try:
        # ── 1. Load episode_result.pkl ─────────────────────────────────────
        pkl_path = condition_dir / "metrics" / "episode_result.pkl"
        with open(pkl_path, "rb") as fh:
            result = pickle.load(fh)

        spec = result.spec
        tag = spec.tag
        n_agents = int(result.n_agents)
        total_steps = int(result.total_steps)

        # ── 2. Read per-episode metrics from metrics.parquet ───────────────
        metrics_df = pd.read_parquet(condition_dir / "metrics" / "metrics.parquet")
        episode_row: dict = metrics_df.iloc[0].to_dict()

        # Augment with fields not in metrics.parquet
        episode_row["n_agents"] = n_agents
        episode_row["cbs_infeasible"] = bool(result.cbs_infeasible)
        episode_row["oracle_noise"] = float(spec.oracle_noise)
        episode_row["sigma_assignment"] = str(spec.sigma_assignment)

        # ── 3. Read timestamps from videos/episode.json ───────────────────
        ep_json_path = condition_dir / "videos" / "episode.json"
        if ep_json_path.exists():
            with open(ep_json_path) as fh:
                ep_json = json.load(fh)
            # Prefer explicit datetime_start; fall back to legacy "timestamp"
            episode_row["datetime_start"] = (
                ep_json.get("datetime_start") or ep_json.get("timestamp")
            )
            episode_row["datetime_end"] = ep_json.get("datetime_end")
        else:
            episode_row["datetime_start"] = None
            episode_row["datetime_end"] = None

        # ── 4. Reconstruct scenario for archetype + heading metadata ───────
        from analysis.replay.scenario import reconstruct_scenario  # noqa: F401
        scen_ctx = reconstruct_scenario(spec, _COMPASS_CFG)

        # ── 5. Build agent_meta rows ───────────────────────────────────────
        agent_meta_rows = []
        n_rev = result.n_reversals if isinstance(result.n_reversals, dict) else {}
        for aid in range(n_agents):
            meta = scen_ctx.per_agent.get(aid, {})
            s = result.starts.get(aid, (None, None))
            g = result.goals.get(aid, (None, None))
            agent_meta_rows.append(
                {
                    "tag": tag,
                    "agent_id": aid,
                    "archetype_id": meta.get("archetype_id"),
                    "fov_deg": meta.get("fov_deg"),
                    "dov_cells": meta.get("dov_cells"),
                    "cr_cells": meta.get("cr_cells"),
                    "mc_steps": meta.get("mc_steps"),
                    "comms": meta.get("comms"),
                    "sigma_i": float(meta.get("sigma", 0.0)),
                    "start_row": s[0] if s else None,
                    "start_col": s[1] if s else None,
                    "goal_row": g[0] if g else None,
                    "goal_col": g[1] if g else None,
                    "heading_initial": scen_ctx.headings_initial.get(aid),
                    "final_status": result.statuses.get(aid),
                    "termination_step": result.termination_steps.get(aid),
                    "n_reversals": int(n_rev.get(aid, 0)),
                }
            )

        # ── 6. Parse episode.log → step rows + trust/rep series ───────────
        trust_series = np.full((n_agents, n_agents, total_steps), np.nan, dtype=np.float32)
        rep_series = np.full((n_agents, n_agents, total_steps), np.nan, dtype=np.float32)
        has_rep = False
        steps_rows = []

        ep_log_path = condition_dir / "logs" / "episode.log"
        if ep_log_path.exists():
            with open(ep_log_path) as fh:
                for raw_line in fh:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    rec = json.loads(raw_line)
                    step_num = int(rec["step"])
                    t_idx = step_num - 1  # 0-based index into series arrays

                    fleet_n_active = rec.get("fleet_n_active", 0)
                    fleet_n_success = rec.get("fleet_n_success", 0)
                    cum_messages = rec.get("cum_messages", 0)
                    n_conflicts = rec.get("n_conflicts", 0)

                    for aid_str, a_rec in rec["agents"].items():
                        aid = int(aid_str)
                        pos = a_rec.get("pos", [None, None])

                        steps_rows.append(
                            {
                                "tag": tag,
                                "step": step_num,
                                "agent_id": aid,
                                "pos_row": pos[0],
                                "pos_col": pos[1],
                                "heading": a_rec.get("heading"),
                                "planned_action": a_rec.get("planner_u_star"),
                                "resolved_action": a_rec.get("action"),
                                "colreg_fired": bool(a_rec.get("colreg_fired", False)),
                                "status": a_rec.get("status"),
                                "planner_step_time_s": float(
                                    a_rec.get("planner_step_time_s", 0.0)
                                ),
                                "fleet_n_active": fleet_n_active,
                                "fleet_n_success": fleet_n_success,
                                "cum_messages": cum_messages,
                                "n_conflicts": n_conflicts,
                            }
                        )

                        # Trust series
                        if 0 <= t_idx < total_steps and 0 <= aid < n_agents:
                            tm = a_rec.get("TM", {})
                            for peer_str, val in tm.items():
                                j = int(peer_str)
                                if 0 <= j < n_agents:
                                    trust_series[aid, j, t_idx] = float(val)
                            trust_series[aid, aid, t_idx] = 1.0  # self

                            rp = a_rec.get("RP", {})
                            if rp:
                                has_rep = True
                                for peer_str, val in rp.items():
                                    j = int(peer_str)
                                    if 0 <= j < n_agents:
                                        rep_series[aid, j, t_idx] = float(val)

        # ── 7. Parse encounters.log ────────────────────────────────────────
        encounter_rows = []
        enc_log_path = condition_dir / "logs" / "encounters.log"
        if enc_log_path.exists():
            with open(enc_log_path) as fh:
                for raw_line in fh:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    rec = json.loads(raw_line)
                    pos_i = rec.get("pos_i", [None, None])
                    pos_j = rec.get("pos_j", [None, None])
                    encounter_rows.append(
                        {
                            "tag": tag,
                            "step": int(rec["step"]),
                            "agent_i": int(rec["agent_i"]),
                            "agent_j": int(rec["agent_j"]),
                            "pos_i_row": pos_i[0],
                            "pos_i_col": pos_i[1],
                            "pos_j_row": pos_j[0],
                            "pos_j_col": pos_j[1],
                            "heading_i": rec.get("heading_i"),
                            "heading_j": rec.get("heading_j"),
                            "rel_heading_deg": rec.get("rel_heading_deg"),
                            "distance": rec.get("distance"),
                            "colreg_rule": rec.get("colreg_rule"),
                            "give_way": rec.get("give_way"),
                            "original_action": rec.get("original_action"),
                            "executed_action": rec.get("executed_action"),
                        }
                    )

        # ── 8. Build tensors and write to NPZ ─────────────────────────────
        belief_final = _densify_belief(result.belief_maps_final, n_agents)
        trust_final = _densify_trust(result.trust_maps_final, n_agents)
        rep_final = _densify_reputation(result.reputation_maps_final, n_agents)

        tensors_dir = _AGG_DIR / "tensors"
        npz_data: dict[str, Any] = {
            "belief_final": belief_final,
            "trust_final": trust_final,
            "trust_series": trust_series,
            "n_agents": np.array(n_agents, dtype=np.int32),
            "n_steps": np.array(total_steps, dtype=np.int32),
        }
        # Only store reputation arrays if they carry non-trivial data
        if not np.all(np.isnan(rep_final)):
            npz_data["reputation_final"] = rep_final
        if has_rep:
            npz_data["reputation_series"] = rep_series
        npz_data["has_reputation"] = np.array(has_rep)

        np.savez_compressed(tensors_dir / f"{tag}.npz", **npz_data)

        return {
            "episode": episode_row,
            "steps": steps_rows,
            "encounters": encounter_rows,
            "agent_meta": agent_meta_rows,
            "experiment": experiment,
            "tag": tag,
            "status": "ok",
            "error": None,
        }

    except Exception as exc:  # noqa: BLE001
        err_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        logger.error("Failed to process %s: %s", task_dict.get("condition_dir"), err_msg)
        empty_result["error"] = err_msg
        return empty_result
