"""HMM-based trajectory scoring (optional).

Requires :mod:`hmmlearn`.  When unavailable we expose
:data:`HMM_AVAILABLE = False` and :func:`hmm_score` raises
:class:`RuntimeError`.  The facade silently drops ``"hmm"`` from the
default method list if the package is missing.

Model
-----
Fit a Gaussian HMM on the ``(row, col)`` observations of trajectory
``a`` with ``n_states`` hidden states, then score the log-likelihood of
trajectory ``b`` under that model.  We return the length-normalised
log-likelihood as the raw score and a ``sigmoid(ll_per_step)`` mapping
into ``[0, 1]`` as the similarity (so "identical to train" is near 1).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

LOG = logging.getLogger("analysis.similarity.hmm")

try:
    from hmmlearn import hmm as _hmm  # type: ignore

    HMM_AVAILABLE = True
except Exception:  # pragma: no cover - optional dep
    _hmm = None  # type: ignore[assignment]
    HMM_AVAILABLE = False


def _sigmoid(x: float) -> float:
    if x >= 0:
        ez = np.exp(-x)
        return float(1.0 / (1.0 + ez))
    ez = np.exp(x)
    return float(ez / (1.0 + ez))


def hmm_score(
    a: np.ndarray,
    b: np.ndarray,
    *,
    n_states: int = 4,
    n_iter: int = 20,
    random_state: int = 0,
) -> tuple[float, float]:
    """Fit GHMM on ``a``, score ``b``; return ``(raw_ll_per_step, sim)``.

    Gracefully returns ``(nan, 0.0)`` with a log warning if fitting fails
    (e.g. fewer samples than states, singular covariance).
    """
    if not HMM_AVAILABLE:
        raise RuntimeError(
            "hmmlearn is not installed; install it or drop 'hmm' from the method list"
        )
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 2 or b.shape[1] != 2:
        raise ValueError("trajectories must be (T, 2) arrays")
    n = min(a.shape[0], b.shape[0])
    if n < max(3, n_states + 1):
        return float("nan"), 0.0
    model: Any = _hmm.GaussianHMM(
        n_components=int(n_states),
        covariance_type="diag",
        n_iter=int(n_iter),
        random_state=int(random_state),
        tol=1e-3,
    )
    try:
        model.fit(a)
        ll = float(model.score(b))
    except Exception as exc:  # pragma: no cover - numerical edge cases
        LOG.warning("hmm_score failed (%s)", exc)
        return float("nan"), 0.0
    per_step = ll / float(b.shape[0])
    # Map to [0, 1]; empirically per_step is a negative number (log-density),
    # so exp bounds it strictly positive and sigmoid stabilises the tails.
    sim = _sigmoid(per_step)
    return per_step, float(sim)
