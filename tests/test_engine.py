"""Tests for the data filter engine core modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_filter_engine.core.engine import FilterEngine
from data_filter_engine.core.filters import (
    Condition,
    FilterPipeline,
    MLFilterConfig,
    RuleFilterConfig,
    StatsFilterConfig,
)
from data_filter_engine.core.ingest import detect_format, read_chunks


@pytest.fixture
def sample_df() -> pd.DataFrame:
    return pd.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "age": [25, -5, 45, 200, 30],
        "revenue": [1000.0, 2000.0, 3000.0, 4000.0, 1_000_000.0],
        "email": ["a@b.com", None, "bad", "c@d.com", "e@f.com"],
    })


@pytest.fixture
def tmp_csv(tmp_path: Path) -> Path:
    df = pd.DataFrame({
        "id": range(1000),
        "age": np.random.default_rng(42).integers(18, 80, size=1000),
        "revenue": np.random.default_rng(42).normal(5000, 1200, size=1000).round(2),
        "clicks": np.random.default_rng(42).integers(0, 500, size=1000),
    })
    path = tmp_path / "data.csv"
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

def test_detect_format_csv() -> None:
    assert detect_format(Path("foo.csv")) == "csv"
    assert detect_format(Path("bar.tsv")) == "csv"


def test_detect_format_parquet() -> None:
    assert detect_format(Path("foo.parquet")) == "parquet"
    assert detect_format(Path("bar.pq")) == "parquet"


def test_read_chunks_csv(tmp_csv: Path) -> None:
    chunks = list(read_chunks(tmp_csv, chunk_size=200))
    assert len(chunks) == 5
    assert sum(len(c) for c in chunks) == 1000


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------

def test_rule_filter(sample_df: pd.DataFrame) -> None:
    cfg = RuleFilterConfig(
        conditions=[
            Condition(column="age", operator=">=", value=0),
            Condition(column="age", operator="<=", value=120),
            Condition(column="email", operator="not_null"),
        ]
    )
    pipeline = FilterPipeline([cfg])
    result = pipeline.apply(sample_df)
    assert len(result) == 3  # ids 1, 3, 5 (email not null and age in bounds)
    assert list(result["id"]) == [1, 3, 5]


def test_rule_regex_filter(sample_df: pd.DataFrame) -> None:
    cfg = RuleFilterConfig(
        conditions=[Condition(column="email", operator="regex", value=r".+@.+\..+")]
    )
    pipeline = FilterPipeline([cfg])
    result = pipeline.apply(sample_df)
    assert len(result) == 3
    assert list(result["id"]) == [1, 4, 5]


def test_stats_zscore_filter() -> None:
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 100],
    })
    cfg = StatsFilterConfig(columns=["x"], method="zscore", threshold=1.9)
    pipeline = FilterPipeline([cfg])
    result = pipeline.apply(df)
    assert len(result) == 4
    assert 100 not in result["x"].values


def test_stats_iqr_filter() -> None:
    df = pd.DataFrame({
        "x": [1, 2, 3, 4, 5, 1000],
    })
    cfg = StatsFilterConfig(columns=["x"], method="iqr", threshold=1.5)
    pipeline = FilterPipeline([cfg])
    result = pipeline.apply(df)
    assert len(result) == 5
    assert 1000 not in result["x"].values


def test_ml_filter() -> None:
    rng = np.random.default_rng(42)
    normal = rng.normal(0, 1, size=(100, 2))
    outliers = rng.normal(10, 1, size=(10, 2))
    df = pd.DataFrame(
        np.vstack([normal, outliers]),
        columns=["a", "b"],
    )
    cfg = MLFilterConfig(columns=["a", "b"], contamination=0.05)
    pipeline = FilterPipeline([cfg])
    result = pipeline.apply(df)
    # Should drop some outliers but retain most normal points
    assert len(result) >= 90


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

def test_engine_run_csv(tmp_csv: Path, tmp_path: Path) -> None:
    configs = [
        StatsFilterConfig(columns=["revenue"], method="zscore", threshold=3.0),
    ]
    engine = FilterEngine(
        filter_configs=configs,
        max_workers=2,
        chunk_size=200,
    )
    out = tmp_path / "out.parquet"
    result = engine.run(tmp_csv, out)
    assert result.status == "completed"
    assert result.total_original == 1000
    assert result.total_retained > 0
    assert result.total_dropped >= 0
    assert out.exists()


def test_engine_multiple_filters(tmp_csv: Path, tmp_path: Path) -> None:
    configs = [
        RuleFilterConfig(conditions=[Condition(column="age", operator=">=", value=18)]),
        StatsFilterConfig(columns=["revenue"], method="zscore", threshold=3.0),
    ]
    engine = FilterEngine(
        filter_configs=configs,
        max_workers=2,
        chunk_size=200,
        output_format="csv",
    )
    out = tmp_path / "out.csv"
    result = engine.run(tmp_csv, out)
    assert result.status == "completed"
    assert out.exists()
