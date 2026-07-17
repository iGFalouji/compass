"""Tests for trajectory-similarity primitives.

The tests assert three properties that must hold for *every* method:

1. **Identity**: similarity of a trajectory to itself is exactly ``1.0``.
2. **Symmetry**: ``sim(a, b) == sim(b, a)``.
3. **Monotonicity w.r.t. shift**: similarity decreases as one trajectory
   is translated further from the reference.

These hold independent of which library back-end actually runs the
computation (tslearn, similaritymeasures, scipy, or the numpy fallback).
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis.similarity import (
    dtw,
    edr,
    euclidean_mean,
    frechet,
    hausdorff,
    lcss,
    path_identical,
    st_match,
)
from analysis.similarity.heading import heading_agreement, speed_agreement

METHODS = [
    ("euclidean_mean", euclidean_mean),
    ("dtw", dtw),
    ("lcss", lcss),
    ("edr", edr),
    ("frechet", frechet),
    ("hausdorff", hausdorff),
    ("st_match", st_match),
]


def _line(offset: float = 0.0, length: int = 20) -> np.ndarray:
    t = np.arange(length, dtype=np.float64)
    return np.column_stack([t, np.full_like(t, offset)])


@pytest.mark.parametrize("name,fn", METHODS)
def test_identity(name, fn):
    a = _line()
    d, sim = fn(a, a.copy())
    assert sim == pytest.approx(1.0, abs=1e-9), f"{name} sim_identity={sim}"
    # LCSS returns "matched count" as its distance field (inverted semantic),
    # so only the non-LCSS methods should report a zero distance at identity.
    if name != "lcss":
        assert d == pytest.approx(0.0, abs=1e-9), f"{name} d_identity={d}"


@pytest.mark.parametrize("name,fn", METHODS)
def test_symmetry(name, fn):
    a = _line(offset=0.0)
    b = _line(offset=2.0)
    _, sim_ab = fn(a, b)
    _, sim_ba = fn(b, a)
    assert sim_ab == pytest.approx(sim_ba, abs=1e-6), f"{name}: {sim_ab} vs {sim_ba}"


@pytest.mark.parametrize("name,fn", METHODS)
def test_shift_monotonicity(name, fn):
    a = _line(offset=0.0)
    small = _line(offset=1.0)
    large = _line(offset=5.0)
    _, sim_small = fn(a, small)
    _, sim_large = fn(a, large)
    assert sim_small >= sim_large - 1e-9, (
        f"{name}: sim should drop with larger shift ({sim_small=}, {sim_large=})"
    )


def test_path_identical():
    a = np.array([[0, 0], [1, 0], [2, 1]])
    b = np.array([[0, 0], [1, 0], [2, 1]])
    c = np.array([[0, 0], [1, 0], [2, 2]])
    assert path_identical(a, b)
    assert not path_identical(a, c)


def test_heading_and_speed_agreement_identity():
    h = np.array([0, 1, 1, 2, 3], dtype=np.int16)
    _, sim_h = heading_agreement(h, h.copy())
    assert sim_h == pytest.approx(1.0)

    pos = np.array([[0, 0], [1, 0], [1, 1], [2, 1]], dtype=np.float64)
    _, sim_s = speed_agreement(pos, pos.copy())
    assert sim_s == pytest.approx(1.0)


def test_heading_partial_agreement():
    h1 = np.array([0, 1, 1, 2], dtype=np.int16)
    h2 = np.array([0, 1, 2, 2], dtype=np.int16)
    _, sim = heading_agreement(h1, h2)
    assert sim == pytest.approx(0.75)
