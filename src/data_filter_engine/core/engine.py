"""Parallel processing engine that orchestrates ingest + filter + sink."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import structlog

from data_filter_engine.core.filters import FilterConfig, FilterPipeline
from data_filter_engine.core.ingest import Format, detect_format, read_chunks

logger = structlog.get_logger()


def _process_chunk(
    chunk_dict: dict[str, Any],
    filter_configs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Picklable worker: rebuild DataFrame, run filters, return serialized result."""
    import pandas as pd
    from data_filter_engine.core.filters import (
        FilterPipeline,
        MLFilterConfig,
        RuleFilterConfig,
        StatsFilterConfig,
    )

    df = pd.DataFrame(chunk_dict)

    configs: list[FilterConfig] = []
    for c in filter_configs:
        t = c["type"]
        if t == "rule":
            configs.append(RuleFilterConfig.model_validate(c))
        elif t == "stats":
            configs.append(StatsFilterConfig.model_validate(c))
        elif t == "ml":
            configs.append(MLFilterConfig.model_validate(c))

    pipeline = FilterPipeline(configs)
    filtered, metrics = pipeline.apply_chunk(df)
    return {
        "records": filtered.to_dict(orient="records"),
        "metrics": metrics,
    }


@dataclass
class JobResult:
    job_id: str
    input_path: Path
    output_path: Path
    total_original: int = 0
    total_retained: int = 0
    total_dropped: int = 0
    chunk_metrics: list[dict[str, Any]] = field(default_factory=list)
    status: str = "pending"
    error: str | None = None


class FilterEngine:
    def __init__(
        self,
        filter_configs: Sequence[FilterConfig],
        max_workers: int | None = None,
        chunk_size: int = 100_000,
        output_format: Format = "parquet",
    ) -> None:
        self.filter_configs = list(filter_configs)
        self.max_workers = max_workers
        self.chunk_size = chunk_size
        self.output_format = output_format

    def run(
        self,
        input_path: Path,
        output_path: Path | None = None,
        input_format: Format | None = None,
    ) -> JobResult:
        job_id = str(uuid.uuid4())[:8]
        fmt = input_format or detect_format(input_path)
        if output_path is None:
            suffix = ".parquet" if self.output_format == "parquet" else ".csv"
            output_path = Path(f"filtered_{job_id}{suffix}")

        result = JobResult(
            job_id=job_id,
            input_path=input_path,
            output_path=output_path,
            status="running",
        )
        logger.info(
            "job_started",
            job_id=job_id,
            input=str(input_path),
            output=str(output_path),
            workers=self.max_workers,
        )

        # Serialize filter configs for pickling
        filter_dicts = [c.model_dump() for c in self.filter_configs]

        # Collect filtered chunks
        filtered_chunks: list[pd.DataFrame] = []

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            for chunk in read_chunks(input_path, fmt, self.chunk_size):
                future = executor.submit(
                    _process_chunk,
                    chunk.to_dict(orient="list"),
                    filter_dicts,
                )
                futures[future] = chunk

            for future in as_completed(futures):
                try:
                    payload = future.result()
                    df_chunk = pd.DataFrame(payload["records"])
                    metrics = payload["metrics"]
                    if not df_chunk.empty:
                        filtered_chunks.append(df_chunk)
                    result.chunk_metrics.append(metrics)
                    result.total_original += metrics["original"]
                    result.total_retained += metrics["retained"]
                    result.total_dropped += metrics["dropped"]
                    logger.info(
                        "chunk_finished",
                        job_id=job_id,
                        chunk_retained=metrics["retained"],
                        chunk_dropped=metrics["dropped"],
                    )
                except Exception as exc:
                    logger.error("chunk_failed", job_id=job_id, error=str(exc))
                    result.error = str(exc)
                    result.status = "failed"
                    raise

        # Write output
        if filtered_chunks:
            combined = pd.concat(filtered_chunks, ignore_index=True)
            if self.output_format == "parquet":
                combined.to_parquet(output_path, index=False)
            else:
                combined.to_csv(output_path, index=False)
            logger.info(
                "sink_written",
                job_id=job_id,
                rows=len(combined),
                path=str(output_path),
            )
        else:
            # Empty result: write empty frame with same schema as first chunk if possible
            empty = pd.DataFrame()
            if self.output_format == "parquet":
                empty.to_parquet(output_path, index=False)
            else:
                empty.to_csv(output_path, index=False)

        result.status = "completed"
        logger.info(
            "job_completed",
            job_id=job_id,
            total_original=result.total_original,
            total_retained=result.total_retained,
            drop_rate=result.total_dropped / result.total_original
            if result.total_original
            else 0.0,
        )
        return result
