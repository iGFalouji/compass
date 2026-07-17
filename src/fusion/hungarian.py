"""Hungarian assignment for cross-source object association.

Per spec §2.7 and §3.5 step (3):
* Rows    = local observations ``L_i(t)`` (+ existing belief entries).
* Columns = received object reports from a neighbour ``j``'s payload.
* Cost    = Euclidean position distance in cells.
* Matches with cost > ``delta_max = 2`` are discarded.

The matched pairs give per-(i, j, k) position errors used to update
the trust map ``TM_i^j(t)`` (§2.5).  They are also used by
:mod:`fusion.aggregation` to merge per-object estimates in
:mod:`fusion.aggregation.fuse_belief`.

Backwards compatibility
-----------------------
``match_detections(prev, curr, delta_max)`` is preserved so existing
callers keep compiling.  The canonical entry point for the §2.7
cross-source association is :func:`match_position_sets`.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment


def match_position_sets(
    rows: list[tuple[int, int]],
    cols: list[tuple[int, int]],
    delta_max: float,
) -> list[tuple[int, int, float]]:
    """Minimum-cost Hungarian match over two position sets.

    Parameters
    ----------
    rows, cols : lists of (r, c) grid cells.
    delta_max : maximum Euclidean association distance (cells).

    Returns
    -------
    list of (row_idx, col_idx, euclidean_distance) for accepted matches.
    """
    n_r, n_c = len(rows), len(cols)
    if n_r == 0 or n_c == 0:
        return []
    cost = np.full((n_r, n_c), fill_value=1e9)
    for i, (pr, pc) in enumerate(rows):
        for j, (qr, qc) in enumerate(cols):
            d = math.sqrt((pr - qr) ** 2 + (pc - qc) ** 2)
            if d <= delta_max:
                cost[i, j] = d
    row_ind, col_ind = linear_sum_assignment(cost)
    out: list[tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= delta_max:
            out.append((int(r), int(c), float(cost[r, c])))
    return out


def match_detections(
    prev_detections: list[tuple[int, tuple[int, int]]],
    curr_detections: list[tuple[int, tuple[int, int]]],
    delta_max: float,
) -> list[tuple[int, int]]:
    """Match agent detections across two consecutive time steps.

    Parameters
    ----------
    prev_detections : list of (agent_id, (r, c)) from step t-1
    curr_detections : list of (agent_id, (r, c)) from step t
    delta_max : maximum association distance (cells)

    Returns
    -------
    list of (prev_idx, curr_idx) matched pairs
    """
    n_prev = len(prev_detections)
    n_curr = len(curr_detections)
    if n_prev == 0 or n_curr == 0:
        return []

    # Build cost matrix
    cost = np.full((n_prev, n_curr), fill_value=1e9)
    for i, (_, (pr, pc)) in enumerate(prev_detections):
        for j, (_, (cr, cc)) in enumerate(curr_detections):
            d = math.sqrt((pr - cr) ** 2 + (pc - cc) ** 2)
            if d <= delta_max:
                cost[i, j] = d

    row_ind, col_ind = linear_sum_assignment(cost)
    matches = []
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= delta_max:
            matches.append((r, c))
    return matches
