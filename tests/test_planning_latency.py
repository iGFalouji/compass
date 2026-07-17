"""Tests for M17 planning-latency metric (§7.6)."""

from __future__ import annotations

from dataclasses import dataclass, field

from metrics import CBS_TIMEOUT_SENTINEL_S
from metrics.m17_pl import m17_planning_latency


@dataclass
class _Spec:
    architecture: str = "dec"


@dataclass
class _FakeResult:
    pl_dec_s: float = 0.35
    pl_cbs_s: float | None = 1.0
    cbs_infeasible: bool = False
    spec: _Spec = field(default_factory=_Spec)


def test_planning_latency_computes_plr() -> None:
    pl = m17_planning_latency(_FakeResult(), CBS_TIMEOUT_SENTINEL_S)
    assert pl["PL_dec_s"] == 0.35
    assert pl["PL_CBS_s"] == 1.0
    assert abs(pl["PLR"] - (1.0 / 0.35)) < 1e-9


def test_planning_latency_timeout_yields_nan_plr() -> None:
    pl = m17_planning_latency(
        _FakeResult(pl_cbs_s=CBS_TIMEOUT_SENTINEL_S),
        CBS_TIMEOUT_SENTINEL_S,
    )
    assert pl["PLR"] != pl["PLR"]  # NaN


def test_planning_latency_handles_none_cbs() -> None:
    pl = m17_planning_latency(_FakeResult(pl_cbs_s=None), CBS_TIMEOUT_SENTINEL_S)
    assert pl["PL_CBS_s"] != pl["PL_CBS_s"]
    assert pl["PLR"] != pl["PLR"]
