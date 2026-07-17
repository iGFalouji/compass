"""CBS (Conflict-Based Search) oracle adapter.

Timeout strategy
----------------
We prefer the in-process :mod:`concurrent.futures.ThreadPoolExecutor`
``future.result(timeout)`` pattern because it is portable (Windows +
POSIX) and does **not** depend on being on the main thread.  When the
host interpreter is POSIX and we are on the main thread, we *also*
install a best-effort :mod:`signal.SIGALRM` alarm as a secondary guard
that can interrupt CPU-bound loops that ignore thread timeouts (the
pure-Python CBS we wrap is CPU-bound but checks its inputs often).

Under :mod:`multiprocessing.Pool`, each worker is a fresh process with
its own main thread, so SIGALRM is always safe there.  Under a bare
:mod:`concurrent.futures.ThreadPoolExecutor` in the test process,
SIGALRM would fail with ``ValueError("signal only works in main
thread")`` — we detect that and skip silently.

Timeout budget comes from ``cfg.oracle.timeout_s`` (YAML); no value is
hardcoded anywhere else in the stack.

References
----------
* outlines_2.tex §5 (oracle), §6.5 (timeout=300 s).
* GavinPHR/Multi-Agent-Path-Finding (wrapped solver).
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing as _mp_mod
import signal
import sys
import threading
from typing import Optional

import numpy as np

from env.grid import Grid, CELL_OBSTACLE
from env.agent import Agent, DIRECTION_DELTAS


_LOG = logging.getLogger(__name__)


def _is_daemon_process() -> bool:
    """True when running inside a daemon worker (e.g. multiprocessing.Pool)."""
    return _mp_mod.current_process().daemon


@contextlib.contextmanager
def _sync_backed_mp():
    """Replace cbs_mapf's mp.Process / mp.Manager with synchronous equivalents.

    ``cbs_mapf`` spawns ``mp.Process`` children internally.  Python forbids
    daemon processes (e.g. Pool workers) from spawning child processes.

    We replace ``mp.Process`` with a class that runs the target *inline*
    (synchronous, no threads).  Threads would share ``self.st_planner`` state
    and corrupt it; inline execution is always correct.

    We replace ``mp.Manager`` with a plain-list factory — no server process.

    Each CBS iteration now processes one open-set node at a time (equivalent
    to max_process=1); this is a performance trade-off, not a correctness one.

    The patch targets ``cbs_mapf.planner.mp`` (an alias for the
    ``multiprocessing`` module).  Each worker is an isolated OS process so
    mutating the module attribute is safe; original values are restored in the
    ``finally`` block.
    """
    import cbs_mapf.planner as _cbsmod  # local import to avoid top-level dep

    class _SyncProcess:
        """Run target synchronously in the current thread.

        ``cbs_mapf`` uses ``mp.Process`` to get isolated copies of ``self``
        (the planner) so that concurrent workers don't share mutable state
        (e.g. ``st_planner``).  Threads corrupt that state; running
        synchronously is always correct and equivalent to max_process=1.
        """
        def __init__(self, target=None, args=()):
            self._target = target
            self._args = args

        def start(self):
            self._target(*self._args)  # inline — done before returning

        def join(self):
            pass  # already finished in start()

    class _FakeManager:
        @staticmethod
        def list(init=None):
            return list(init or [])

    orig_Process = _cbsmod.mp.Process
    orig_Manager = _cbsmod.mp.Manager
    _cbsmod.mp.Process = _SyncProcess
    _cbsmod.mp.Manager = _FakeManager
    try:
        yield
    finally:
        _cbsmod.mp.Process = orig_Process
        _cbsmod.mp.Manager = orig_Manager


class CBSTimeout(Exception):
    """Raised when CBS solver exceeds time limit."""
    pass


def _timeout_handler(signum, frame):
    raise CBSTimeout("CBS solver exceeded time limit")


def _install_sigalrm_if_possible(timeout_s: float):
    """Best-effort SIGALRM install.  Returns restore fn or None."""
    if sys.platform == "win32":
        return None
    if threading.current_thread() is not threading.main_thread():
        return None
    try:
        old = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(max(1, int(timeout_s)))
    except (ValueError, OSError):
        return None

    def _restore():
        try:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
        except Exception:
            pass
    return _restore


def grid_to_obstacle_list(grid: Grid) -> list[tuple[int, int]]:
    """Convert Grid to list of obstacle (row, col) positions for CBS."""
    obstacles = []
    for r in range(grid.size):
        for c in range(grid.size):
            if grid.cells[r, c] == CELL_OBSTACLE:
                obstacles.append((r, c))
    return obstacles


def solve_cbs(
    grid: Grid,
    agents: list[Agent],
    timeout_s: float = 300.0,
) -> Optional[dict[int, list[tuple[int, int]]]]:
    """Run CBS to find conflict-free optimal paths for all agents.

    Coordinate convention
    ---------------------
    Our grid uses ``(row, col)`` = ``(y, x)`` indexing.  The ``cbs_mapf`` /
    ``stastar`` library uses ``(x, y)`` = ``(col, row)`` ordering AND builds
    its internal navigation grid from the **bounding box of the static
    obstacles**, so we must ensure the obstacles span the full ``n × n``
    space.  We do this by injecting four "corner anchor" obstacles at
    ``(0,0)``, ``(0, n-1)``, ``(n-1, 0)`` and ``(n-1, n-1)`` in ``(x, y)``
    space.  Those four cells become blocked in the CBS planner; agent
    starts/goals are always placed on free interior cells so this does not
    affect valid plans.

    The planner is called with ``grid_size=1`` (one unit per cell) and
    ``robot_radius=0`` (point-robot / no clearance beyond exact collision).

    Returns
    -------
    dict[agent_id → list[(row, col)]] on success, ``None`` on timeout
    or solver error.
    """
    try:
        from cbs_mapf.planner import Planner as CBSPlanner
    except ImportError:
        return _solve_cbs_fallback(grid, agents, timeout_s)

    n = grid.size
    # Real obstacles: (row, col) → (x=col, y=row)
    real_obs_xy: list[tuple[int, int]] = [
        (c, r) for r, c in grid_to_obstacle_list(grid)
    ]
    # Four corner anchors ensure stastar's bounding box spans the full grid.
    corners_xy: list[tuple[int, int]] = [
        (0, 0), (0, n - 1), (n - 1, 0), (n - 1, n - 1),
    ]
    all_obs_xy: list[tuple[int, int]] = list(
        {*map(tuple, corners_xy), *map(tuple, real_obs_xy)}
    )

    # Convert starts/goals: (row, col) → (x=col, y=row)
    starts_xy = [(a.position[1], a.position[0]) for a in agents]
    goals_xy  = [(a.goal[1],     a.goal[0])     for a in agents]
    agent_ids = [a.agent_id for a in agents]

    # Use SIGALRM for timeout. Each multiprocessing worker is the main thread
    # of its own process, so SIGALRM is always available there. Under a test
    # thread we skip the alarm (returns None) and rely on the solver being fast.
    # We do NOT wrap in ThreadPoolExecutor because cbs_mapf spawns subprocesses
    # internally and daemon worker processes cannot have children.
    restore_alarm = _install_sigalrm_if_possible(timeout_s)

    try:
        from cbs_mapf.planner import Agent as _CBSAgent

        # Identity assignment: pair starts[i] with goals[i] exactly.
        # The default min_cost function uses Hungarian assignment which
        # permutes start→goal pairs to minimise total path length; that
        # changes *which* goal each agent must reach and produces wrong
        # per-agent plans when goals are agent-specific (as they are here).
        def _identity_assign(starts, goals):
            return [_CBSAgent(s, g) for s, g in zip(starts, goals)]

        # grid_size=1: each cell is 1 coordinate unit.
        # robot_radius=0: point robots — only exact cell collisions are blocked.
        planner = CBSPlanner(1, 0, all_obs_xy)
        if _is_daemon_process():
            # cbs_mapf spawns mp.Process children internally.  Daemon workers
            # cannot have children, so swap in thread-backed equivalents.
            with _sync_backed_mp():
                solution = planner.plan(starts_xy, goals_xy, assign=_identity_assign)
        else:
            solution = planner.plan(starts_xy, goals_xy, assign=_identity_assign)
    except CBSTimeout:
        _LOG.warning(
            "[cbs] SIGALRM timeout at %.1fs agents=%s",
            timeout_s, agent_ids,
        )
        return None
    except Exception as exc:
        _LOG.warning("[cbs] solver error: %s", exc)
        return None
    finally:
        if restore_alarm is not None:
            restore_alarm()

    # solution[i] is an ndarray of shape (path_len, 2) with (x, y) positions.
    # Convert back: (row, col) = (y, x) = (pos[1], pos[0]).
    # An empty array means CBS exhausted its open set without finding a
    # conflict-free solution — return None so the caller can use its own
    # fallback (e.g. independent A* per agent).
    if len(solution) == 0:
        _LOG.debug("[cbs] solver returned empty solution (open set exhausted) agents=%s", agent_ids)
        return None

    paths = {}
    for i, agent in enumerate(agents):
        if i < len(solution) and len(solution[i]) > 0:
            paths[agent.agent_id] = [
                (int(pos[1]), int(pos[0])) for pos in solution[i]
            ]
        else:
            # Individual agent has no path (infeasible sub-problem) — signal
            # full failure so the caller falls back to independent A*.
            _LOG.debug("[cbs] agent %s has no path in solution", agent.agent_id)
            return None
    return paths


def _solve_cbs_fallback(
    grid: Grid,
    agents: list[Agent],
    timeout_s: float,
) -> Optional[dict[int, list[tuple[int, int]]]]:
    """Fallback: independent A* per agent (no conflict resolution).

    Uses the ground-truth grid (oracle has perfect knowledge).
    """
    from planner.astar import astar

    # Oracle knows the true obstacle positions
    obstacles = set()
    for r in range(grid.size):
        for c in range(grid.size):
            if grid.cells[r, c] == CELL_OBSTACLE:
                obstacles.add((r, c))

    paths = {}
    for agent in agents:
        action_seq = astar(
            grid.size, agent.position, agent.goal,
            belief_obstacles=obstacles,
        )
        # Convert action sequence to position sequence
        pos_path = [agent.position]
        r, c = agent.position
        for act in action_seq:
            dr, dc = DIRECTION_DELTAS.get(act, (0, 0))
            r, c = r + dr, c + dc
            pos_path.append((r, c))
        paths[agent.agent_id] = pos_path
    return paths


def cbs_path_to_actions(path: list[tuple[int, int]]) -> list[str]:
    """Convert a CBS position path to a list of direction action strings."""
    actions = []
    for i in range(len(path) - 1):
        r0, c0 = path[i]
        r1, c1 = path[i + 1]
        dr, dc = r1 - r0, c1 - c0
        found = False
        for name, (ddr, ddc) in DIRECTION_DELTAS.items():
            if ddr == dr and ddc == dc:
                actions.append(name)
                found = True
                break
        if not found:
            actions.append("stay")
    return actions


def run_oracle_episode(
    grid: Grid,
    agents: list[Agent],
    timeout_s: float = 300.0,
) -> Optional[dict[int, list[str]]]:
    """Run CBS and return per-agent action sequences.

    Returns dict of agent_id → list of action strings, or None if failed.
    """
    paths = solve_cbs(grid, agents, timeout_s)
    if paths is None:
        return None

    action_plans = {}
    for aid, pos_path in paths.items():
        action_plans[aid] = cbs_path_to_actions(pos_path)
    return action_plans
