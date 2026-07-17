"""Batched Parquet writers for the aggregation pipeline.

Produces four output tables under ``aggregated_dir/``:

    episodes.parquet        — one row per condition  (≈ 9 195 rows)
    steps_E1.parquet        ┐
    steps_E2.parquet        │ one row per (episode, step, agent)
    steps_E3.parquet        │ partitioned by experiment to keep file sizes
    steps_E4.parquet        │ manageable
    steps_E5.parquet        ┘
    encounters.parquet      — one row per COLREG encounter event
    agent_meta.parquet      — one row per (episode, agent)

Steps are written incrementally using :class:`pyarrow.parquet.ParquetWriter`
to avoid accumulating all rows in memory.  The other three tables are
buffered in lists and written at :meth:`~AggregationWriters.close`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

# ── Pyarrow schemas (explicit dtypes ensure consistency across batches) ─────────

_STEPS_SCHEMA = pa.schema(
    [
        ("tag", pa.string()),
        ("step", pa.int32()),
        ("agent_id", pa.int16()),
        ("pos_row", pa.int16()),
        ("pos_col", pa.int16()),
        ("heading", pa.string()),
        ("planned_action", pa.string()),
        ("resolved_action", pa.string()),
        ("colreg_fired", pa.bool_()),
        ("status", pa.string()),
        ("planner_step_time_s", pa.float32()),
        ("fleet_n_active", pa.int16()),
        ("fleet_n_success", pa.int16()),
        ("cum_messages", pa.int32()),
        ("n_conflicts", pa.int16()),
    ]
)

_ENCOUNTERS_SCHEMA = pa.schema(
    [
        ("tag", pa.string()),
        ("step", pa.int32()),
        ("agent_i", pa.int16()),
        ("agent_j", pa.int16()),
        ("pos_i_row", pa.int16()),
        ("pos_i_col", pa.int16()),
        ("pos_j_row", pa.int16()),
        ("pos_j_col", pa.int16()),
        ("heading_i", pa.string()),
        ("heading_j", pa.string()),
        ("rel_heading_deg", pa.float32()),
        ("distance", pa.float32()),
        ("colreg_rule", pa.string()),
        ("give_way", pa.int16()),
        ("original_action", pa.string()),
        ("executed_action", pa.string()),
    ]
)

_AGENT_META_SCHEMA = pa.schema(
    [
        ("tag", pa.string()),
        ("agent_id", pa.int16()),
        ("archetype_id", pa.string()),
        ("fov_deg", pa.int16()),
        ("dov_cells", pa.int16()),
        ("cr_cells", pa.int16()),
        ("mc_steps", pa.int16()),
        ("comms", pa.bool_()),
        ("sigma_i", pa.float32()),
        ("start_row", pa.int16()),
        ("start_col", pa.int16()),
        ("goal_row", pa.int16()),
        ("goal_col", pa.int16()),
        ("heading_initial", pa.string()),
        ("final_status", pa.string()),
        ("termination_step", pa.int32()),
        ("n_reversals", pa.int32()),
    ]
)


def _rows_to_table(rows: list[dict], schema: pa.Schema) -> pa.Table:
    """Convert a list of row dicts to a PyArrow Table, casting to *schema*."""
    df = pd.DataFrame(rows)
    # Fill columns that are missing from the DataFrame with null
    for field in schema:
        if field.name not in df.columns:
            df[field.name] = None
    return pa.Table.from_pandas(df[list(schema.names)], schema=schema, safe=False)


class AggregationWriters:
    """Manages all output Parquet files for the aggregation pipeline.

    Usage::

        with AggregationWriters(aggregated_dir, experiments, outputs_cfg) as w:
            for result in pool_results:
                w.consume(result)

    Or manually::

        w = AggregationWriters(...)
        w.consume(result)
        ...
        w.close()
    """

    def __init__(
        self,
        aggregated_dir: str | Path,
        experiments: list[str],
        write_episodes: bool = True,
        write_steps: bool = True,
        write_encounters: bool = True,
        write_agent_meta: bool = True,
        step_flush_every: int = 500,
    ) -> None:
        self._agg_dir = Path(aggregated_dir)
        self._agg_dir.mkdir(parents=True, exist_ok=True)

        self._write_episodes = write_episodes
        self._write_steps = write_steps
        self._write_encounters = write_encounters
        self._write_agent_meta = write_agent_meta
        self._step_flush_every = step_flush_every

        # ── Accumulation buffers ──
        self._episode_rows: list[dict] = []
        self._encounter_rows: list[dict] = []
        self._agent_meta_rows: list[dict] = []

        # Per-experiment step buffers and ParquetWriters
        self._steps_buf: dict[str, list[dict]] = {exp: [] for exp in experiments}
        self._steps_writers: dict[str, Optional[pq.ParquetWriter]] = {
            exp: None for exp in experiments
        }
        self._steps_counts: dict[str, int] = {exp: 0 for exp in experiments}

        # Counters
        self.n_ok = 0
        self.n_error = 0
        self.error_tags: list[str] = []

    def _get_steps_writer(self, experiment: str) -> pq.ParquetWriter:
        if self._steps_writers[experiment] is None:
            out_path = self._agg_dir / f"steps_{experiment}.parquet"
            self._steps_writers[experiment] = pq.ParquetWriter(
                str(out_path), _STEPS_SCHEMA, compression="snappy"
            )
        return self._steps_writers[experiment]  # type: ignore[return-value]

    def _flush_steps(self, experiment: str) -> None:
        buf = self._steps_buf[experiment]
        if not buf:
            return
        table = _rows_to_table(buf, _STEPS_SCHEMA)
        self._get_steps_writer(experiment).write_table(table)
        self._steps_counts[experiment] += len(buf)
        buf.clear()

    def consume(self, result: dict) -> None:
        """Ingest one worker result dict."""
        if result["status"] != "ok":
            self.n_error += 1
            self.error_tags.append(result.get("condition_dir", result.get("tag", "?")))
            return

        self.n_ok += 1
        exp = result["experiment"]

        if self._write_episodes and result.get("episode"):
            self._episode_rows.append(result["episode"])

        if self._write_encounters and result.get("encounters"):
            self._encounter_rows.extend(result["encounters"])

        if self._write_agent_meta and result.get("agent_meta"):
            self._agent_meta_rows.extend(result["agent_meta"])

        if self._write_steps and result.get("steps"):
            self._steps_buf[exp].extend(result["steps"])
            if len(self._steps_buf[exp]) >= self._step_flush_every * 20:
                # Flush when buffer is large (20× flush_every rows per episode on avg)
                self._flush_steps(exp)

    def close(self) -> None:
        """Flush all remaining buffers and finalise all Parquet files."""
        # Flush remaining step buffers
        if self._write_steps:
            for exp in list(self._steps_buf.keys()):
                self._flush_steps(exp)
            for exp, writer in self._steps_writers.items():
                if writer is not None:
                    writer.close()
                    logger.info(
                        "steps_%s.parquet closed  (%d rows)",
                        exp,
                        self._steps_counts[exp],
                    )

        # Write flat tables
        if self._write_episodes and self._episode_rows:
            ep_path = self._agg_dir / "episodes.parquet"
            pd.DataFrame(self._episode_rows).to_parquet(ep_path, index=False, compression="snappy")
            logger.info("episodes.parquet  (%d rows)", len(self._episode_rows))

        if self._write_encounters and self._encounter_rows:
            enc_path = self._agg_dir / "encounters.parquet"
            table = _rows_to_table(self._encounter_rows, _ENCOUNTERS_SCHEMA)
            pq.write_table(table, str(enc_path), compression="snappy")
            logger.info("encounters.parquet  (%d rows)", len(self._encounter_rows))

        if self._write_agent_meta and self._agent_meta_rows:
            meta_path = self._agg_dir / "agent_meta.parquet"
            table = _rows_to_table(self._agent_meta_rows, _AGENT_META_SCHEMA)
            pq.write_table(table, str(meta_path), compression="snappy")
            logger.info("agent_meta.parquet  (%d rows)", len(self._agent_meta_rows))

    def __enter__(self) -> "AggregationWriters":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def summary(self) -> str:
        lines = [
            f"  OK:     {self.n_ok}",
            f"  Error:  {self.n_error}",
        ]
        if self.error_tags:
            shown = self.error_tags[:10]
            lines.append("  Failed conditions (first 10):")
            lines.extend(f"    {t}" for t in shown)
            if len(self.error_tags) > 10:
                lines.append(f"    ... and {len(self.error_tags) - 10} more")
        return "\n".join(lines)
