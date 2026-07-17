"""Heading- and speed-based agreement metrics.

These operate on discrete heading codes (0..8 following
``analysis.replay.bundle.DIRECTION_NAMES``) and per-step displacements
(in cells, so on our 50×50 grid the discrete speeds are {0, 1, √2}).
"""

from __future__ import annotations

import numpy as np


def _pad_to_equal(a: np.ndarray, b: np.ndarray, pad_value: int | float = -1):
    n = max(a.shape[0], b.shape[0])
    if a.shape[0] < n:
        a = np.concatenate([a, np.full(n - a.shape[0], pad_value, dtype=a.dtype)])
    if b.shape[0] < n:
        b = np.concatenate([b, np.full(n - b.shape[0], pad_value, dtype=b.dtype)])
    return a, b


def heading_agreement(
    a_codes: np.ndarray,
    b_codes: np.ndarray,
    *,
    ignore_stay: bool = False,
) -> tuple[float, float]:
    """Fraction of time steps where two heading series agree.

    Heading codes are integers into :data:`analysis.replay.bundle.DIRECTION_NAMES`
    (``9`` is ``"stay"``; see :data:`DIRECTION_INDEX`).

    Parameters
    ----------
    ignore_stay:
        If ``True``, steps where either trajectory shows "stay"
        (``DIRECTION_INDEX["stay"]``) are excluded from the denominator
        — useful when comparing active portions of paths only.
    """
    a_codes = np.asarray(a_codes, dtype=np.int16)
    b_codes = np.asarray(b_codes, dtype=np.int16)
    a_codes, b_codes = _pad_to_equal(a_codes, b_codes, pad_value=-1)
    mask = (a_codes >= 0) & (b_codes >= 0)
    if ignore_stay:
        # Code 8 is "stay" per DIRECTION_NAMES order.
        mask &= (a_codes != 8) & (b_codes != 8)
    if not mask.any():
        return 0.0, 1.0
    agree = (a_codes[mask] == b_codes[mask]).mean()
    # Expose "disagreement count" as the raw distance metric.
    disagree = int((a_codes[mask] != b_codes[mask]).sum())
    return float(disagree), float(agree)


def speed_agreement(
    a_path: np.ndarray,
    b_path: np.ndarray,
    *,
    tolerance: float = 0.01,
) -> tuple[float, float]:
    """Agreement on per-step speed (Euclidean displacement per step).

    The grid produces discrete speeds {0, 1, √2} so a tight tolerance
    (default 0.01) essentially counts exact matches; a looser value lets
    near-diagonal moves align across modes that chose ``E`` vs ``NE``.
    """
    a = np.asarray(a_path, dtype=np.float64)
    b = np.asarray(b_path, dtype=np.float64)
    if a.shape[0] < 2 or b.shape[0] < 2:
        return 0.0, 1.0
    sp_a = np.linalg.norm(np.diff(a, axis=0), axis=1)
    sp_b = np.linalg.norm(np.diff(b, axis=0), axis=1)
    n = max(sp_a.shape[0], sp_b.shape[0])
    if sp_a.shape[0] < n:
        sp_a = np.pad(sp_a, (0, n - sp_a.shape[0]), mode="edge")
    if sp_b.shape[0] < n:
        sp_b = np.pad(sp_b, (0, n - sp_b.shape[0]), mode="edge")
    agree = (np.abs(sp_a - sp_b) <= tolerance).mean()
    l1 = float(np.mean(np.abs(sp_a - sp_b)))
    return l1, float(agree)


def path_identical(a_path: np.ndarray, b_path: np.ndarray) -> bool:
    """Convenience: strict bitwise equality of two ``(T, 2)`` paths."""
    a = np.asarray(a_path)
    b = np.asarray(b_path)
    if a.shape != b.shape:
        return False
    return bool(np.array_equal(a, b))
