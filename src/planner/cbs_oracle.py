"""CBS oracle wrapper with timeout + M17 timing.

Timeouts and sentinel values come from ``cfg.oracle.timeout_s`` (see
``configs/experiment.yaml``).  When the solver exceeds the timeout the
caller receives ``(None, timeout_s, True)`` and is expected to log the
failure (agent ids, scenario) at WARNING level.

SIGALRM note
------------
The underlying ``solve_cbs`` in :mod:`oracle.cbs_adapter` uses
``signal.SIGALRM`` to enforce the timeout.  SIGALRM can only be armed
from the main thread of a process.  Our parallel runner uses
``multiprocessing.Pool``, which forks a new process per worker — each
worker's main thread is the one that calls into the oracle, so SIGALRM
is safe.  Do NOT dispatch CBS into a ``ThreadPoolExecutor``; use a
process pool only.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Optional

from oracle.cbs_adapter import run_oracle_episode

# Large-but-bounded fallback used only when the caller does not supply a
# timeout explicitly.  Keep strictly greater than the YAML default so a
# misconfigured call still terminates.
CBS_TIMEOUT_SENTINEL_S: float = 3600.0

_LOG = logging.getLogger(__name__)


def solve_episode_with_timing(
    grid: Any,
    agents: list[Any],
    timeout_s: float = CBS_TIMEOUT_SENTINEL_S,
) -> tuple[Optional[dict[int, list[str]]], float, bool]:
    """Run CBS on (grid, agents) with a wall-clock budget.

    Parameters
    ----------
    grid : Grid-like object understood by ``oracle.cbs_adapter``.
    agents : iterable with ``agent_id``, ``position``, ``goal`` attributes.
    timeout_s : seconds; when exceeded the solver is abandoned.

    Returns
    -------
    (plan, planning_time_s, infeasible)
        plan = dict[agent_id, list[str]] on success, ``None`` on failure.
        planning_time_s = wall-clock seconds spent in the solver.
        infeasible = True iff the solver hit the timeout.
    """
    t0 = time.perf_counter()
    plan = run_oracle_episode(grid, agents, timeout_s=timeout_s)
    elapsed = time.perf_counter() - t0

    if plan is None:
        if elapsed >= timeout_s:
            agent_ids = [getattr(a, "agent_id", i) for i, a in enumerate(agents)]
            _LOG.warning(
                "[cbs] timeout after %.1fs (budget=%.1fs) agents=%s",
                elapsed, timeout_s, agent_ids,
            )
            return None, elapsed, True
        return None, elapsed, False
    return plan, elapsed, False
