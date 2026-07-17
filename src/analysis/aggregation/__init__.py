"""COMPASS aggregation pipeline.

Submodules
----------
config  — :class:`AggregationConfig` dataclass and YAML loader
scan    — :func:`scan_condition_dirs` — discover all processable episodes
worker  — :func:`process_episode` — per-episode worker (multiprocessing safe)
writers — :class:`AggregationWriters` — batched Parquet / NPZ writers
"""
