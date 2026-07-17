"""Top-level similarity API that drives per-method comparisons.

:func:`similarity_report` scores one pair of trajectories under a chosen
set of methods. :func:`pairwise_similarity` applies it across a labelled
mapping (typically ``load_group()``'s output, one bundle per aggregation
mode) to produce per-method ``(label_a, label_b)`` matrices.

Both functions accept either :class:`analysis.replay.bundle.Trajectory`
objects or raw ``(T, 2)`` ``ndarray`` paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from analysis.replay.bundle import Trajectory
from analysis.similarity.core import (
    dtw,
    edr,
    euclidean_mean,
    frechet,
    hausdorff,
    lcss,
    st_match,
)
from analysis.similarity.heading import (
    heading_agreement,
    speed_agreement,
)
from analysis.similarity.hmm import HMM_AVAILABLE, hmm_score


# ── method dispatch ────────────────────────────────────────────────────────────

def _method_positions(a: np.ndarray, b: np.ndarray, **kw):
    out: dict[str, tuple[float, float]] = {}
    out["euclidean"] = euclidean_mean(a, b)
    out["dtw"] = dtw(a, b, band=kw.get("dtw_band"))
    out["lcss"] = lcss(
        a, b,
        epsilon_cells=kw.get("epsilon_cells", 1.5),
        delta_steps=kw.get("delta_steps", 5),
    )
    out["edr"] = edr(a, b, epsilon_cells=kw.get("epsilon_cells", 1.5))
    out["frechet"] = frechet(a, b)
    out["hausdorff"] = hausdorff(a, b)
    out["st_match"] = st_match(
        a, b,
        sigma_s=kw.get("sigma_s", 2.0),
        sigma_t=kw.get("sigma_t", 3.0),
    )
    return out


DEFAULT_METHODS: tuple[str, ...] = (
    "euclidean", "dtw", "lcss", "edr", "frechet", "hausdorff", "st_match",
    "heading", "speed",
)


@dataclass
class SimilarityResult:
    """Per-method scores for a single pair of trajectories.

    ``distances`` holds the raw metric value per method; ``similarities``
    holds the normalised ``[0, 1]`` version. ``agent_id`` is filled in
    when comparing a single agent across episodes; ``None`` indicates
    the score was aggregated across all agents.
    """

    label_a: str
    label_b: str
    agent_id: int | None
    distances: dict[str, float]
    similarities: dict[str, float]

    def to_series(self) -> pd.Series:
        flat: dict[str, float] = {}
        for k, v in self.distances.items():
            flat[f"{k}_d"] = v
        for k, v in self.similarities.items():
            flat[f"{k}_sim"] = v
        return pd.Series(flat, name=f"{self.label_a}|{self.label_b}|A{self.agent_id}")


# ── core per-pair entry point ──────────────────────────────────────────────────

def similarity_report(
    a: Trajectory | np.ndarray,
    b: Trajectory | np.ndarray,
    *,
    agent_id: int | None = None,
    methods: Sequence[str] = DEFAULT_METHODS,
    label_a: str = "a",
    label_b: str = "b",
    **method_kwargs: Any,
) -> SimilarityResult:
    """Compare two trajectories under a set of similarity methods.

    When ``a`` / ``b`` are :class:`Trajectory` objects and ``agent_id``
    is ``None``, the report aggregates per-agent distances across all
    agents (mean for distance, mean for similarity) — useful when a
    fleet-level summary is what you want. Set ``agent_id`` to pick a
    single agent.
    """
    methods = tuple(methods)

    # Resolve per-agent path tensors.
    if isinstance(a, Trajectory) and isinstance(b, Trajectory):
        if agent_id is None:
            # aggregate over all common agents
            common = sorted(set(a.agent_ids.tolist()) & set(b.agent_ids.tolist()))
            if not common:
                raise ValueError("no common agents between the two trajectories")
            per_agent: list[SimilarityResult] = []
            for aid in common:
                per_agent.append(
                    similarity_report(
                        a, b,
                        agent_id=int(aid),
                        methods=methods,
                        label_a=label_a, label_b=label_b,
                        **method_kwargs,
                    )
                )
            # aggregate
            d_keys = per_agent[0].distances.keys()
            s_keys = per_agent[0].similarities.keys()
            d_avg = {
                k: float(np.nanmean([p.distances[k] for p in per_agent])) for k in d_keys
            }
            s_avg = {
                k: float(np.nanmean([p.similarities[k] for p in per_agent])) for k in s_keys
            }
            return SimilarityResult(
                label_a=label_a, label_b=label_b, agent_id=None,
                distances=d_avg, similarities=s_avg,
            )
        a_path = a.agent_path(int(agent_id))
        b_path = b.agent_path(int(agent_id))
        a_head = a.agent_headings(int(agent_id))
        b_head = b.agent_headings(int(agent_id))
    else:
        a_path = np.asarray(a, dtype=np.float64)
        b_path = np.asarray(b, dtype=np.float64)
        a_head = None
        b_head = None

    distances: dict[str, float] = {}
    similarities: dict[str, float] = {}

    pos_scores = _method_positions(a_path, b_path, **method_kwargs)
    for name in methods:
        if name in pos_scores:
            d, s = pos_scores[name]
        elif name == "heading":
            if a_head is None or b_head is None:
                d, s = float("nan"), float("nan")
            else:
                d, s = heading_agreement(a_head, b_head)
        elif name == "speed":
            d, s = speed_agreement(a_path, b_path)
        elif name == "hmm":
            if not HMM_AVAILABLE:
                d, s = float("nan"), float("nan")
            else:
                d, s = hmm_score(a_path, b_path, **{
                    k: v for k, v in method_kwargs.items()
                    if k in {"n_states", "n_iter", "random_state"}
                })
        else:
            raise ValueError(f"unknown similarity method: {name}")
        distances[name] = float(d)
        similarities[name] = float(s)

    return SimilarityResult(
        label_a=label_a, label_b=label_b, agent_id=agent_id,
        distances=distances, similarities=similarities,
    )


# ── pairwise across labelled bundles ───────────────────────────────────────────

def pairwise_similarity(
    labelled: Mapping[str, Trajectory],
    *,
    methods: Sequence[str] = DEFAULT_METHODS,
    per_agent: bool = False,
    **method_kwargs: Any,
) -> pd.DataFrame:
    """Compute pairwise similarity across a ``{label: Trajectory}`` map.

    Returns a long-form DataFrame with columns:

    ``label_a, label_b, agent_id, method, distance, similarity``.

    When ``per_agent=True`` the ``agent_id`` column carries individual
    agent ids; otherwise it is the fleet-aggregated ``None`` row.
    """
    labels = list(labelled.keys())
    rows: list[dict[str, Any]] = []
    for i, la in enumerate(labels):
        for lb in labels[i:]:
            a = labelled[la]
            b = labelled[lb]
            agents = (
                sorted(set(a.agent_ids.tolist()) & set(b.agent_ids.tolist()))
                if per_agent
                else [None]
            )
            for aid in agents:
                res = similarity_report(
                    a, b,
                    agent_id=aid,
                    methods=methods,
                    label_a=la, label_b=lb,
                    **method_kwargs,
                )
                for method in methods:
                    rows.append({
                        "label_a": la,
                        "label_b": lb,
                        "agent_id": aid,
                        "method": method,
                        "distance": res.distances.get(method, float("nan")),
                        "similarity": res.similarities.get(method, float("nan")),
                    })
    return pd.DataFrame(rows)


def similarity_matrix(
    long_df: pd.DataFrame,
    *,
    method: str,
    value: str = "similarity",
    agent_id: int | None = None,
) -> pd.DataFrame:
    """Pivot the output of :func:`pairwise_similarity` into a square matrix.

    Fills the symmetric half automatically (the upper-triangle output of
    :func:`pairwise_similarity` lists each unordered pair once).
    """
    sub = long_df[long_df["method"] == method]
    if agent_id is None:
        sub = sub[sub["agent_id"].isna()]
    else:
        sub = sub[sub["agent_id"] == agent_id]
    if sub.empty:
        raise ValueError(f"no rows for method={method} agent_id={agent_id}")
    labels = sorted(set(sub["label_a"]) | set(sub["label_b"]))
    mat = pd.DataFrame(np.nan, index=labels, columns=labels, dtype=float)
    for _, row in sub.iterrows():
        mat.loc[row["label_a"], row["label_b"]] = row[value]
        mat.loc[row["label_b"], row["label_a"]] = row[value]
    return mat
