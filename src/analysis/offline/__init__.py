"""Offline metrics package for COMPASS aggregated data analysis.

Compute, augment, and derive paper metrics from the aggregated Parquet
dataset without re-running the simulator.

Pipeline stages
---------------
1. **Passthrough** — copy pre-computed columns from ``episodes.parquet``.
2. **Tensor**      — optionally recompute belief/trust-based metrics from
                     ``tensors/{tag}.npz`` (parallel workers).
3. **Batch**       — cross-episode metrics such as M10_NR (noise resilience
                     slope across sigma values).
4. **Derived**     — metrics assembled from other columns (NQG).

Public entry point: :func:`run` in :mod:`analysis.offline.runner`.
"""
