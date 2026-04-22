"""Composable filter primitives and pipeline execution."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator
from sklearn.ensemble import IsolationForest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config models
# ---------------------------------------------------------------------------

class Condition(BaseModel):
    column: str
    operator: Literal["==", "!=", ">", ">=", "<", "<=", "regex", "not_null", "is_null"]
    value: Any | None = None

    @model_validator(mode="after")
    def _check_value(self) -> "Condition":
        if self.operator in ("not_null", "is_null") and self.value is not None:
            raise ValueError("not_null / is_null filters must have value=None")
        if self.operator not in ("not_null", "is_null") and self.value is None:
            raise ValueError(f"operator {self.operator} requires a value")
        return self


class RuleFilterConfig(BaseModel):
    type: Literal["rule"] = "rule"
    conditions: list[Condition] = Field(default_factory=list)


class StatsFilterConfig(BaseModel):
    type: Literal["stats"] = "stats"
    columns: list[str]
    method: Literal["zscore", "iqr"] = "zscore"
    threshold: float = 3.0

    @field_validator("columns")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("columns must not be empty")
        return v


class MLFilterConfig(BaseModel):
    type: Literal["ml"] = "ml"
    columns: list[str]
    contamination: float = 0.05
    random_state: int = 42

    @field_validator("columns")
    @classmethod
    def _non_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("columns must not be empty")
        return v


FilterConfig = RuleFilterConfig | StatsFilterConfig | MLFilterConfig


# ---------------------------------------------------------------------------
# Filter implementations
# ---------------------------------------------------------------------------

class Filter(ABC):
    @abstractmethod
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a *subset* of rows that pass the filter."""
        ...


class RuleFilter(Filter):
    def __init__(self, config: RuleFilterConfig) -> None:
        self.config = config

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        mask = pd.Series(True, index=df.index)
        for cond in self.config.conditions:
            col = cond.column
            op = cond.operator
            val = cond.value
            if op == "not_null":
                mask &= df[col].notna()
            elif op == "is_null":
                mask &= df[col].isna()
            elif op == "regex":
                pattern = re.compile(str(val))
                mask &= df[col].astype(str).str.match(pattern, na=False)
            else:
                # Vectorized comparison using pandas operators
                left = df[col]
                right = pd.Series([val] * len(df), index=df.index)
                if pd.api.types.is_numeric_dtype(left) and isinstance(val, (int, float)):
                    right = pd.Series([val] * len(df), index=df.index)
                else:
                    right = pd.Series([str(val)] * len(df), index=df.index)
                    left = left.astype(str)
                if op == "==":
                    mask &= left == right
                elif op == "!=":
                    mask &= left != right
                elif op == ">":
                    mask &= left > right
                elif op == ">=":
                    mask &= left >= right
                elif op == "<":
                    mask &= left < right
                elif op == "<=":
                    mask &= left <= right
        return df[mask]


class StatsFilter(Filter):
    def __init__(self, config: StatsFilterConfig) -> None:
        self.config = config

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in self.config.columns if c in df.columns]
        if not cols:
            logger.warning("stats_filter_no_columns_matched", wanted=self.config.columns)
            return df

        numeric = df[cols].select_dtypes(include=[np.number])
        if numeric.empty:
            return df

        mask = pd.Series(True, index=df.index)
        if self.config.method == "zscore":
            means = numeric.mean()
            stds = numeric.std(ddof=0).replace(0, np.nan)
            zscores = ((numeric - means) / stds).abs()
            mask &= zscores.max(axis=1) <= self.config.threshold
        elif self.config.method == "iqr":
            q1 = numeric.quantile(0.25)
            q3 = numeric.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            in_bounds = (numeric >= lower) & (numeric <= upper)
            mask &= in_bounds.all(axis=1)
        return df[mask]


class MLFilter(Filter):
    def __init__(self, config: MLFilterConfig) -> None:
        self.config = config

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in self.config.columns if c in df.columns]
        if not cols:
            logger.warning("ml_filter_no_columns_matched", wanted=self.config.columns)
            return df

        numeric = df[cols].select_dtypes(include=[np.number])
        if numeric.empty:
            return df

        # Fill missing with median for the model
        filled = numeric.fillna(numeric.median())
        if filled.empty or len(filled) < 2:
            return df

        clf = IsolationForest(
            contamination=self.config.contamination,
            random_state=self.config.random_state,
            n_estimators=min(100, max(10, len(filled) // 10)),
        )
        clf.fit(filled)
        preds = clf.predict(filled)  # 1 = inlier, -1 = outlier
        mask = pd.Series(preds == 1, index=numeric.index)
        return df.loc[mask[mask].index]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class FilterPipeline:
    def __init__(self, configs: Sequence[FilterConfig]) -> None:
        self.filters: list[Filter] = []
        for cfg in configs:
            if isinstance(cfg, RuleFilterConfig):
                self.filters.append(RuleFilter(cfg))
            elif isinstance(cfg, StatsFilterConfig):
                self.filters.append(StatsFilter(cfg))
            elif isinstance(cfg, MLFilterConfig):
                self.filters.append(MLFilter(cfg))
            else:
                raise TypeError(f"Unknown filter config: {type(cfg)}")

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        original_len = len(df)
        current = df
        for f in self.filters:
            current = f.apply(current)
        dropped = original_len - len(current)
        logger.info(
            "pipeline_applied",
            original=original_len,
            retained=len(current),
            dropped=dropped,
        )
        return current

    def apply_chunk(self, df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Apply and return metrics for a single chunk."""
        original = len(df)
        filtered = self.apply(df)
        metrics = {
            "original": original,
            "retained": len(filtered),
            "dropped": original - len(filtered),
            "drop_rate": round((original - len(filtered)) / original, 4) if original else 0.0,
        }
        return filtered, metrics
