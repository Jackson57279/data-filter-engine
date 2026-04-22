"""Streaming chunked ingestion for CSV and Parquet."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pandas as pd
import pyarrow.parquet as pq

logger = logging.getLogger(__name__)

Format = Literal["csv", "parquet"]


def detect_format(path: Path) -> Format:
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        return "csv"
    if suffix in (".parquet", ".pq"):
        return "parquet"
    raise ValueError(f"Unsupported file format: {suffix}")


def read_chunks(
    path: Path,
    format: Format | None = None,
    chunk_size: int = 100_000,
) -> Iterator[pd.DataFrame]:
    """Yield DataFrame chunks from a large file."""
    fmt = format or detect_format(path)
    logger.info("ingest_start", path=str(path), format=fmt, chunk_size=chunk_size)

    if fmt == "csv":
        reader = pd.read_csv(
            path,
            chunksize=chunk_size,
            engine="c",
            low_memory=False,
        )
        for i, chunk in enumerate(reader):
            logger.debug("chunk_read", chunk_index=i, rows=len(chunk))
            yield chunk
    elif fmt == "parquet":
        pf = pq.ParquetFile(path)
        for i, batch in enumerate(pf.iter_batches(batch_size=chunk_size)):
            chunk = batch.to_pandas()
            logger.debug("chunk_read", chunk_index=i, rows=len(chunk))
            yield chunk
    else:
        raise ValueError(f"Unsupported format: {fmt}")

    logger.info("ingest_complete", path=str(path))
