"""Trajectory-similarity primitives.

Library dispatch
----------------

Every public function attempts an optimised path first (tslearn,
similaritymeasures, scipy) and falls back to a numpy reference
implementation if the library is unavailable.  This keeps behaviour
identical in unconfigured environments while letting production runs
benefit from C-optimised back-ends on long trajectories.

Back-ends currently used (see module docstrings for rationale):

* DTW     → :mod:`tslearn.metrics.dtw` (C-backed).
* LCSS    → :mod:`tslearn.metrics.lcss` (C-backed, ε-tolerance).
* Fréchet → :mod:`similaritymeasures.frechet_dist` (numpy, fast).
* Hausdorff → :func:`scipy.spatial.distance.directed_hausdorff`.
* EDR / ST-match / Euclidean → numpy reference (no good library fit).

All public functions accept two ``(T, 2)`` float arrays and return a
``(distance, normalised_similarity)`` tuple. Identical inputs ⇒
``similarity == 1.0`` for every method.
"""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np

LOG = logging.getLogger("analysis.similarity.core")

# ── optional backends ─────────────────────────────────────────────────────────

try:
    from tslearn.metrics import dtw as _tslearn_dtw
    from tslearn.metrics import lcss as _tslearn_lcss

    TSLEARN_AVAILABLE = True
except Exception:  # pragma: no cover - optional dep
    _tslearn_dtw = None  # type: ignore[assignment]
    _tslearn_lcss = None  # type: ignore[assignment]
    TSLEARN_AVAILABLE = False

try:
    import similaritymeasures as _simmeas  # type: ignore

    SIMMEAS_AVAILABLE = True
except Exception:  # pragma: no cover
    _simmeas = None  # type: ignore[assignment]
    SIMMEAS_AVAILABLE = False

try:
    from scipy.spatial.distance import directed_hausdorff as _scipy_dh

    SCIPY_AVAILABLE = True
except Exception:  # pragma: no cover
    _scipy_dh = None  # type: ignore[assignment]
    SCIPY_AVAILABLE = False


# ── helpers ───────────────────────────────────────────────────────────────────

def _as_path(x: np.ndarray | Sequence) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError(f"expected (T, 2) array, got shape {arr.shape}")
    return arr


def _sim_from_distance(d: float) -> float:
    """Map a non-negative distance to a similarity in ``(0, 1]``.

    ``d == 0 ⇒ sim == 1``; ``d → ∞ ⇒ sim → 0``.
    """
    return float(1.0 / (1.0 + float(d)))


# ── Euclidean (baseline) ──────────────────────────────────────────────────────

def euclidean_mean(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Step-wise mean Euclidean distance with edge-padding to equal length."""
    a = _as_path(a)
    b = _as_path(b)
    if a.shape[0] != b.shape[0]:
        n = max(a.shape[0], b.shape[0])
        if a.shape[0] < n:
            a = np.pad(a, ((0, n - a.shape[0]), (0, 0)), mode="edge")
        if b.shape[0] < n:
            b = np.pad(b, ((0, n - b.shape[0]), (0, 0)), mode="edge")
    d = float(np.mean(np.linalg.norm(a - b, axis=1)))
    return d, _sim_from_distance(d)


# ── DTW ───────────────────────────────────────────────────────────────────────

def dtw(
    a: np.ndarray,
    b: np.ndarray,
    *,
    band: int | None = None,
) -> tuple[float, float]:
    """Dynamic Time Warping on Euclidean step costs.

    Primary back-end: ``tslearn.metrics.dtw`` (C-optimised).
    ``band`` maps to a ``sakoe_chiba_radius`` global constraint when set.
    """
    a = _as_path(a)
    b = _as_path(b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0, 1.0
    if TSLEARN_AVAILABLE:
        if band is not None:
            d = float(_tslearn_dtw(
                a, b,
                global_constraint="sakoe_chiba",
                sakoe_chiba_radius=int(band),
            ))
        else:
            d = float(_tslearn_dtw(a, b))
    else:
        d = _dtw_numpy(a, b, band=band)
    d_per_step = d / max(1, a.shape[0] + b.shape[0])
    return d, _sim_from_distance(d_per_step)


def _dtw_numpy(a: np.ndarray, b: np.ndarray, *, band: int | None = None) -> float:
    """Reference numpy DTW (fallback). Row-vectorised to keep the inner
    loop cheap; only the left-dependency is Python-level."""
    n, m = a.shape[0], b.shape[0]
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    INF = np.inf
    prev = np.full(m + 1, INF)
    curr = np.full(m + 1, INF)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr[:] = INF
        if band is not None:
            j_lo = max(1, i - band)
            j_hi = min(m, i + band)
        else:
            j_lo, j_hi = 1, m
        up_left = prev[j_lo - 1: j_hi]
        up = prev[j_lo: j_hi + 1]
        row_min = np.minimum(up_left, up)
        c_row = cost[i - 1, j_lo - 1: j_hi]
        for k, j in enumerate(range(j_lo, j_hi + 1)):
            curr[j] = c_row[k] + min(row_min[k], curr[j - 1])
        prev, curr = curr, prev
    return float(prev[m])


# ── LCSS ──────────────────────────────────────────────────────────────────────

def lcss(
    a: np.ndarray,
    b: np.ndarray,
    *,
    epsilon_cells: float = 1.5,
    delta_steps: int = 5,
) -> tuple[float, float]:
    """Longest Common Subsequence (ε-tolerance).

    Primary back-end: ``tslearn.metrics.lcss`` — returns a similarity
    score ``1 - LCSS / min(N, M)``; we invert it back to a raw match
    count for the distance field for consistency with our facade.
    """
    a = _as_path(a)
    b = _as_path(b)
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return 0.0, 0.0
    if TSLEARN_AVAILABLE:
        # tslearn.lcss signature: lcss(x, y, eps=..., sakoe_chiba_radius=None, ...)
        # Returns a similarity in [0, 1] already.
        sim = float(_tslearn_lcss(
            a, b,
            eps=float(epsilon_cells),
            global_constraint="sakoe_chiba",
            sakoe_chiba_radius=int(delta_steps),
        ))
        matched = float(sim * float(min(n, m)))
        return matched, sim
    return _lcss_numpy(a, b, epsilon_cells=epsilon_cells, delta_steps=delta_steps)


def _lcss_numpy(
    a: np.ndarray,
    b: np.ndarray,
    *,
    epsilon_cells: float,
    delta_steps: int,
) -> tuple[float, float]:
    n, m = a.shape[0], b.shape[0]
    within = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) <= epsilon_cells
    table = np.zeros((n + 1, m + 1), dtype=np.int32)
    for i in range(1, n + 1):
        j_lo = max(1, i - delta_steps)
        j_hi = min(m, i + delta_steps)
        row_prev = table[i - 1]
        row_curr = table[i]
        within_row = within[i - 1]
        for j in range(j_lo, j_hi + 1):
            if within_row[j - 1]:
                row_curr[j] = row_prev[j - 1] + 1
            else:
                a_val = row_prev[j]
                b_val = row_curr[j - 1]
                row_curr[j] = a_val if a_val > b_val else b_val
    matched = int(table[n, m])
    sim = matched / float(min(n, m))
    return float(matched), float(sim)


# ── EDR ───────────────────────────────────────────────────────────────────────

def edr(
    a: np.ndarray,
    b: np.ndarray,
    *,
    epsilon_cells: float = 1.5,
) -> tuple[float, float]:
    """Edit Distance on Real sequences (Chen et al. 2005).

    No mainstream library implementation — kept as an in-house
    numpy reference. The match-cost mask is vectorised so only the
    left-dependency loops in Python.
    """
    a = _as_path(a)
    b = _as_path(b)
    n, m = a.shape[0], b.shape[0]
    if n == 0 or m == 0:
        return float(max(n, m)), 0.0 if (n or m) else 1.0
    match_cost = (np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2) > epsilon_cells).astype(np.int32)
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        row_prev = D[i - 1]
        row_curr = D[i]
        mc = match_cost[i - 1]
        for j in range(1, m + 1):
            diag = row_prev[j - 1] + mc[j - 1]
            up = row_prev[j] + 1
            left = row_curr[j - 1] + 1
            row_curr[j] = diag if diag < up and diag < left else (up if up < left else left)
    d = float(D[n, m])
    sim = 1.0 - d / float(max(n, m))
    return d, max(0.0, sim)


# ── Fréchet ───────────────────────────────────────────────────────────────────

def frechet(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Discrete Fréchet distance.

    Primary back-end: ``similaritymeasures.frechet_dist`` (numpy,
    iterative DP — equivalent to Eiter & Mannila 1994 but written for
    performance).
    """
    a = _as_path(a)
    b = _as_path(b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0, 1.0
    if SIMMEAS_AVAILABLE:
        d = float(_simmeas.frechet_dist(a, b))
    else:
        d = _frechet_numpy(a, b)
    return d, _sim_from_distance(d)


def _frechet_numpy(a: np.ndarray, b: np.ndarray) -> float:
    n, m = a.shape[0], b.shape[0]
    dist = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    ca = np.full((n, m), -1.0)
    ca[0, 0] = dist[0, 0]
    for i in range(1, n):
        ca[i, 0] = max(ca[i - 1, 0], dist[i, 0])
    for j in range(1, m):
        ca[0, j] = max(ca[0, j - 1], dist[0, j])
    for i in range(1, n):
        row_prev = ca[i - 1]
        row_curr = ca[i]
        for j in range(1, m):
            min_pred = min(row_prev[j], row_prev[j - 1], row_curr[j - 1])
            d_ij = dist[i, j]
            row_curr[j] = min_pred if min_pred > d_ij else d_ij
    return float(ca[n - 1, m - 1])


# ── Hausdorff ─────────────────────────────────────────────────────────────────

def hausdorff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Symmetric Hausdorff distance.

    Primary back-end: :func:`scipy.spatial.distance.directed_hausdorff`
    (C implementation, shipped with scipy).
    """
    a = _as_path(a)
    b = _as_path(b)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return 0.0, 1.0
    if SCIPY_AVAILABLE:
        d_ab = float(_scipy_dh(a, b)[0])
        d_ba = float(_scipy_dh(b, a)[0])
        d = max(d_ab, d_ba)
    else:
        dmat = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
        d_ab = float(np.max(np.min(dmat, axis=1)))
        d_ba = float(np.max(np.min(dmat, axis=0)))
        d = max(d_ab, d_ba)
    return d, _sim_from_distance(d)


# ── ST-matching ───────────────────────────────────────────────────────────────

def st_match(
    a: np.ndarray,
    b: np.ndarray,
    *,
    sigma_s: float = 2.0,
    sigma_t: float = 3.0,
) -> tuple[float, float]:
    """Spatio-temporal Gaussian-kernel matching.

    For each time step ``t``, score ``exp(-d² / 2σ_s²)`` where ``d`` is
    the Euclidean spatial distance. Edge-pad the shorter trajectory so
    agents that already terminated stay at their final cell (matching
    the loader's forward-fill contract). ``sigma_t`` is reserved for a
    future warped variant where the clocks are free to slide.
    """
    a = _as_path(a)
    b = _as_path(b)
    n_a, n_b = a.shape[0], b.shape[0]
    n = max(n_a, n_b)
    if n == 0:
        return 0.0, 1.0
    if n_a < n:
        a = np.pad(a, ((0, n - n_a), (0, 0)), mode="edge")
    if n_b < n:
        b = np.pad(b, ((0, n - n_b), (0, 0)), mode="edge")
    dt = np.zeros(n, dtype=np.float64)  # aligned clocks
    ds = np.linalg.norm(a - b, axis=1)
    kernel = np.exp(-0.5 * (ds / float(sigma_s)) ** 2
                    - 0.5 * (dt / float(sigma_t)) ** 2)
    sim = float(np.mean(kernel))
    d = float(np.mean(ds))
    return d, sim


__all__ = [
    "SCIPY_AVAILABLE",
    "SIMMEAS_AVAILABLE",
    "TSLEARN_AVAILABLE",
    "dtw",
    "edr",
    "euclidean_mean",
    "frechet",
    "hausdorff",
    "lcss",
    "st_match",
]
