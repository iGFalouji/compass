"""Aggregation pipeline configuration.

Loaded from ``configs/aggregation_config.yaml`` via :func:`load_config`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import yaml


@dataclass
class SourceConfig:
    raw_dir: Path


@dataclass
class DestinationConfig:
    aggregated_dir: Path


@dataclass
class CompassPaths:
    src: Path
    config: Path


@dataclass
class WorkerConfig:
    n_workers: int = 8
    step_flush_every: int = 500


@dataclass
class OutputsConfig:
    episodes: bool = True
    steps: bool = True
    encounters: bool = True
    agent_meta: bool = True
    tensors: bool = True


@dataclass
class TensorsConfig:
    belief_final: bool = True
    trust_final: bool = True
    reputation_final: bool = True
    trust_series: bool = True
    reputation_series: bool = True


@dataclass
class AggregationConfig:
    source: SourceConfig
    destination: DestinationConfig
    compass: CompassPaths
    experiments: List[str] = field(default_factory=lambda: ["E1", "E2", "E3", "E4", "E5"])
    workers: WorkerConfig = field(default_factory=WorkerConfig)
    outputs: OutputsConfig = field(default_factory=OutputsConfig)
    tensors: TensorsConfig = field(default_factory=TensorsConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AggregationConfig":
        with open(path) as fh:
            raw = yaml.safe_load(fh)

        src_cfg = SourceConfig(raw_dir=Path(raw["source"]["raw_dir"]))
        dst_cfg = DestinationConfig(aggregated_dir=Path(raw["destination"]["aggregated_dir"]))
        compass_cfg = CompassPaths(
            src=Path(raw["compass"]["src"]),
            config=Path(raw["compass"]["config"]),
        )
        exp_list: List[str] = raw.get("experiments", {}).get("include", ["E1", "E2", "E3", "E4", "E5"])

        w_raw = raw.get("workers", {})
        workers_cfg = WorkerConfig(
            n_workers=int(w_raw.get("n_workers", 8)),
            step_flush_every=int(w_raw.get("step_flush_every", 500)),
        )

        o_raw = raw.get("outputs", {})
        outputs_cfg = OutputsConfig(
            episodes=bool(o_raw.get("episodes", True)),
            steps=bool(o_raw.get("steps", True)),
            encounters=bool(o_raw.get("encounters", True)),
            agent_meta=bool(o_raw.get("agent_meta", True)),
            tensors=bool(o_raw.get("tensors", True)),
        )

        t_raw = raw.get("tensors", {})
        tensors_cfg = TensorsConfig(
            belief_final=bool(t_raw.get("belief_final", True)),
            trust_final=bool(t_raw.get("trust_final", True)),
            reputation_final=bool(t_raw.get("reputation_final", True)),
            trust_series=bool(t_raw.get("trust_series", True)),
            reputation_series=bool(t_raw.get("reputation_series", True)),
        )

        return cls(
            source=src_cfg,
            destination=dst_cfg,
            compass=compass_cfg,
            experiments=exp_list,
            workers=workers_cfg,
            outputs=outputs_cfg,
            tensors=tensors_cfg,
        )
