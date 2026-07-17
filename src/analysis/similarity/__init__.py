"""Trajectory-similarity metrics for spatio-temporal comparisons.

Methods operate on :class:`analysis.replay.bundle.Trajectory` objects or
on raw ``(T, 2)`` position arrays.  Every method returns both a raw
distance and a ``[0, 1]`` normalised similarity so heat-maps and ranked
comparisons work uniformly across methods.

Available methods
-----------------

* ``euclidean_mean`` — mean per-step Euclidean distance (baseline).
* ``dtw``            — Dynamic Time Warping (Sakoe-Chiba bandable).
* ``lcss``           — Longest Common Subsequence with ε tolerance.
* ``edr``            — Edit Distance on Real sequences (ε tolerance).
* ``frechet``        — Discrete (coupling) Fréchet distance.
* ``hausdorff``      — Symmetric Hausdorff distance.
* ``st_match``       — Spatio-temporal Gaussian kernel match.
* ``heading``        — Heading-agreement ratio (categorical).
* ``speed``          — Step-displacement-agreement (grid speeds).
* ``hmm``            — HMM log-likelihood score (optional dep ``hmmlearn``).
"""

from analysis.similarity.facade import (
    SimilarityResult,
    pairwise_similarity,
    similarity_matrix,
    similarity_report,
)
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
    path_identical,
    speed_agreement,
)
from analysis.similarity.hmm import hmm_score, HMM_AVAILABLE

__all__ = [
    "HMM_AVAILABLE",
    "SimilarityResult",
    "dtw",
    "edr",
    "euclidean_mean",
    "frechet",
    "hausdorff",
    "heading_agreement",
    "hmm_score",
    "lcss",
    "pairwise_similarity",
    "path_identical",
    "similarity_matrix",
    "similarity_report",
    "speed_agreement",
    "st_match",
]
