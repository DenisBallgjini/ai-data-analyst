"""Automatic dataset profiling and semantic type detection for DataAI."""

import math
import re

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_numeric_dtype,
)

from config import PREVIEW_ROWS


DATE_PATTERN = re.compile(
    r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}"
    r"(?:[ T]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?)?$"
)


def safe_number(value) -> float | None:
    """Convert numerical values into JSON-compatible numbers."""

    if pd.isna(value):
        return None

    number = float(value)

    if not math.isfinite(number):
        return None

    return round(number, 4)


def detect_date_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert consistently formatted date columns to datetime."""

    result = df.copy()

    for column in result.columns:
        series = result[column]

        if (
            is_numeric_dtype(series)
            or is_bool_dtype(series)
            or is_datetime64_any_dtype(series)
        ):
            continue

        non_null = series.dropna()

        if non_null.empty:
            continue

        sample = non_null.head(100).astype(str).str.strip()

        if not sample.str.fullmatch(DATE_PATTERN).all():
            continue

        values = non_null.astype(str).str.strip()

        if not values.str.fullmatch(DATE_PATTERN).all():
            continue

        parsed = pd.to_datetime(
            series,
            format="mixed",
            errors="coerce",
        )

        if parsed.notna().sum() == len(non_null):
            # Store UTC timestamps consistently for DuckDB calendar operations.
            if isinstance(parsed.dtype, pd.DatetimeTZDtype):
                parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
            result[column] = parsed

    return result


def detect_column_type(series: pd.Series) -> str:
    """Classify a column according to its analytical role."""

    non_null = series.dropna()

    if non_null.empty:
        return "empty"

    if is_bool_dtype(series):
        return "boolean"

    if is_datetime64_any_dtype(series):
        return "datetime"

    column_name = str(series.name).lower()

    identifier_name = (
        column_name in {"id", "rownames", "row_number", "rownum", "row_index"}
        or column_name.endswith("_id")
        or column_name.startswith("id_")
        or column_name.endswith("_uuid")
    )

    if identifier_name:
        return "identifier"

    if is_numeric_dtype(series):
        return "numeric"

    unique_count = non_null.nunique()
    unique_ratio = unique_count / len(non_null)

    if unique_count <= 50 or unique_ratio <= 0.05:
        return "categorical"

    return "text"


def numeric_statistics(series: pd.Series) -> dict:
    """Calculate descriptive statistics for a numerical column."""

    values = series.dropna()

    if values.empty:
        return {}

    return {
        "mean": safe_number(values.mean()),
        "median": safe_number(values.median()),
        "minimum": safe_number(values.min()),
        "maximum": safe_number(values.max()),
        "std": safe_number(values.std()),
        "q1": safe_number(values.quantile(0.25)),
        "q3": safe_number(values.quantile(0.75)),
    }


def datetime_statistics(series: pd.Series) -> dict:
    """Calculate the date range of a datetime column."""

    values = series.dropna()

    if values.empty:
        return {}

    return {
        "earliest": values.min().isoformat(),
        "latest": values.max().isoformat(),
        "range_days": int(
            (values.max() - values.min()).days
        ),
    }


def categorical_statistics(series: pd.Series) -> dict:
    """Calculate the most frequent categories."""

    values = series.dropna()

    if values.empty:
        return {}

    counts = values.value_counts().head(5)

    return {
        "top_values": [
            {
                "value": str(value),
                "count": int(count),
            }
            for value, count in counts.items()
        ]
    }


def profile_column(series: pd.Series) -> dict:
    """Generate a structured profile for an individual column."""

    column_type = detect_column_type(series)

    total_count = len(series)
    missing_count = int(series.isna().sum())

    missing_percentage = (
        round(missing_count / total_count * 100, 2)
        if total_count
        else 0.0
    )

    statistics = {}

    if column_type == "numeric":
        statistics = numeric_statistics(series)

    elif column_type == "datetime":
        statistics = datetime_statistics(series)

    elif column_type in {"categorical", "boolean"}:
        statistics = categorical_statistics(series)

    return {
        "name": str(series.name),
        "data_type": str(series.dtype),
        "semantic_type": column_type,
        "non_null_count": int(series.notna().sum()),
        "missing_count": missing_count,
        "missing_percentage": missing_percentage,
        "unique_count": int(series.nunique(dropna=True)),
        "statistics": statistics,
    }


def generate_preview(df: pd.DataFrame) -> list[dict]:
    """Generate a JSON-compatible dataset preview."""

    preview = df.head(PREVIEW_ROWS).copy()

    for column in preview.columns:
        if is_datetime64_any_dtype(preview[column]):
            preview[column] = preview[column].map(
                lambda value: (
                    value.isoformat()
                    if pd.notna(value)
                    else None
                )
            )

    preview = preview.astype(object).where(
        preview.notna(),
        None,
    )

    return preview.to_dict(orient="records")


def profile_dataset(df: pd.DataFrame) -> dict:
    """Generate a complete dataset profile."""

    row_count, column_count = df.shape

    total_cells = row_count * column_count
    missing_values = int(df.isna().sum().sum())

    completeness = (
        round(
            (1 - missing_values / total_cells) * 100,
            2,
        )
        if total_cells
        else 0.0
    )

    memory_bytes = int(
        df.memory_usage(index=True, deep=True).sum()
    )

    columns = [
        profile_column(df[column])
        for column in df.columns
    ]

    type_distribution = {}

    for column in columns:
        semantic_type = column["semantic_type"]

        type_distribution[semantic_type] = (
            type_distribution.get(semantic_type, 0) + 1
        )

    return {
        "overview": {
            "rows": int(row_count),
            "columns": int(column_count),
            "total_cells": int(total_cells),
            "missing_values": missing_values,
            "completeness_percentage": completeness,
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_mb": round(
                memory_bytes / (1024 * 1024),
                2,
            ),
        },
        "type_distribution": type_distribution,
        "columns": columns,
        "preview": generate_preview(df),
    }


def prepare_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Prepare a dataset and return its analytical profile."""

    prepared_df = detect_date_columns(df)
    profile = profile_dataset(prepared_df)

    return prepared_df, profile