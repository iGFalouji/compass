"""Per-metric modules (one file per paper metric).

Top-level imports expose the aggregator used by the runner + offline
recomputation entry points.  See ``outlines_2.tex §7`` for the full
metric catalogue.
"""

from metrics.aggregator import compute_all_metrics, CBS_TIMEOUT_SENTINEL_S  # noqa: F401
