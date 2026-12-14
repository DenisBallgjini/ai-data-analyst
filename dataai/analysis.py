"""Deterministic analytical tools for DataAI."""

import json
import math
import time

import pandas as pd

from config import DEFAULT_RESULT_LIMIT

from dataai.profiling import (
    detect_column_type,
    numeric_statistics,
    safe_number,
)

from dataai.sql_engine import DataEngine, SQLEngineError


class AnalysisError(ValueError):
    """Raised when an analytical operation cannot be performed."""


# --------------------------------------------------
# Supported analytical operations
# --------------------------------------------------

DESCRIBE_OPERATIONS = {
    "summary",
    "count",
    "missing",
    "unique",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "q1",
    "q3",
}


GENERAL_OPERATIONS = {
    "count",
    "missing",
    "unique",
}


# --------------------------------------------------
# Column validation
# --------------------------------------------------

def validate_column(
    df: pd.DataFrame,
    column: str,
) -> None:
    """Ensure the requested column exists."""

    if not isinstance(column, str) or not column.strip():
        raise AnalysisError(
            "A valid column name is required."
        )

    if column not in df.columns:
        raise AnalysisError(
            f"Column '{column}' does not exist in the dataset."
        )


def validate_numeric_column(
    df: pd.DataFrame,
    column: str,
) -> None:
    """Ensure a column supports numerical analysis."""

    validate_column(df, column)

    column_type = detect_column_type(df[column])

    if column_type != "numeric":
        raise AnalysisError(
            f"Column '{column}' is classified as "
            f"'{column_type}' and cannot be used "
            "for numerical calculations."
        )


# --------------------------------------------------
# Numerical operations
# --------------------------------------------------

def calculate_numeric_operation(
    series: pd.Series,
    operation: str,
) -> float | int:
    """Execute a predefined numerical operation."""

    values = series.dropna()

    if values.empty:
        raise AnalysisError(
            "No valid numerical values are available."
        )

    if operation == "std" and len(values) < 2:
        raise AnalysisError(
            "Standard deviation requires at least two valid values."
        )

    operations = {
        "sum": values.sum,
        "mean": values.mean,
        "median": values.median,
        "min": values.min,
        "max": values.max,
        "std": values.std,
        "q1": lambda: values.quantile(0.25),
        "q3": lambda: values.quantile(0.75),
    }

    if operation not in operations:
        raise AnalysisError(
            f"Unsupported numerical operation: '{operation}'."
        )

    result = operations[operation]()

    if pd.isna(result) or not math.isfinite(float(result)):
        raise AnalysisError(
            "The calculation did not produce a finite result."
        )

    if (
        pd.api.types.is_integer_dtype(values)
        and operation in {"sum", "min", "max"}
    ):
        return int(result)

    return safe_number(result)


# --------------------------------------------------
# Tool 01 — Descriptive statistics
# --------------------------------------------------

def describe(
    df: pd.DataFrame,
    column: str,
    operation: str = "summary",
) -> dict:
    """Calculate descriptive statistics for a dataset column."""

    start_time = time.perf_counter()

    validate_column(df, column)

    if (
        not isinstance(operation, str)
        or operation not in DESCRIBE_OPERATIONS
    ):
        raise AnalysisError(
            f"Unsupported describe operation: '{operation}'."
        )

    series = df[column]

    column_type = detect_column_type(series)

    total_rows = len(series)
    valid_count = int(series.notna().sum())
    missing_count = int(series.isna().sum())

    warnings = []

    if missing_count > 0:
        warnings.append(
            f"Column '{column}' contains "
            f"{missing_count:,} missing values."
        )

    if operation in GENERAL_OPERATIONS:

        general_results = {
            "count": valid_count,
            "missing": missing_count,
            "unique": int(series.nunique(dropna=True)),
        }

        result = {
            "value": general_results[operation],
        }

    elif operation == "summary":

        result = {
            "count": valid_count,
            "missing": missing_count,
            "unique": int(series.nunique(dropna=True)),
        }

        if column_type == "numeric":

            result.update(
                numeric_statistics(series)
            )

            result["sum"] = calculate_numeric_operation(
                series,
                "sum",
            )

        elif column_type == "datetime":

            values = series.dropna()

            result["earliest"] = values.min().isoformat()
            result["latest"] = values.max().isoformat()

        elif column_type == "empty":

            warnings.append(
                "This column contains no usable values."
            )

    else:

        validate_numeric_column(df, column)

        result = {
            "value": calculate_numeric_operation(
                series,
                operation,
            )
        }

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "tool": "describe",
        "column": column,
        "column_type": column_type,
        "operation": operation,
        "result": result,
        "metadata": {
            "total_rows": total_rows,
            "valid_count": valid_count,
            "missing_count": missing_count,
            "execution_time_ms": round(execution_time, 3),
        },
        "warnings": warnings,
    }


# --------------------------------------------------
# Tool 02 — Aggregation and ranking
# --------------------------------------------------

def aggregate(
    df: pd.DataFrame,
    group_by: str,
    metric: str,
    operation: str = "sum",
    sort: str = "descending",
    limit: int = DEFAULT_RESULT_LIMIT,
) -> dict:
    """Perform grouped aggregation and ranking using DuckDB."""

    start_time = time.perf_counter()

    validate_column(df, group_by)
    validate_column(df, metric)

    if group_by == metric:
        raise AnalysisError(
            "Grouping and metric columns must be different."
        )

    if operation != "count":
        validate_numeric_column(df, metric)

    group_type = detect_column_type(df[group_by])

    if group_type == "empty":
        raise AnalysisError(
            f"Grouping column '{group_by}' contains no usable values."
        )

    warnings = []

    missing_groups = int(df[group_by].isna().sum())

    missing_metrics = int(
        (
            df[group_by].notna()
            & df[metric].isna()
        ).sum()
    )

    if missing_groups > 0:
        warnings.append(
            f"{missing_groups:,} records were excluded because "
            f"'{group_by}' contains missing values."
        )

    if missing_metrics > 0:
        warnings.append(
            f"{missing_metrics:,} missing values in '{metric}' "
            "were excluded from metric calculations."
        )

    total_groups = int(df[group_by].nunique(dropna=True))

    try:
        with DataEngine(df) as engine:
            result_df = engine.aggregate(
                group_by=group_by,
                metric=metric,
                operation=operation,
                sort=sort,
                limit=limit,
            )

    except SQLEngineError as exc:
        raise AnalysisError(str(exc)) from exc

    if result_df.empty:
        raise AnalysisError(
            "No records are available for this aggregation."
        )

    # Convert Pandas and NumPy types to JSON-compatible values.
    records = json.loads(
        result_df.to_json(
            orient="records",
            date_format="iso",
            double_precision=15,
        )
    )

    # Normalize numerical precision.
    for record in records:
        value = record["metric_value"]

        if isinstance(value, float):
            record["metric_value"] = safe_number(value)

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "tool": "aggregate",
        "group_by": group_by,
        "metric": metric,
        "operation": operation,
        "sort": sort,
        "limit": limit,
        "result": records,
        "metadata": {
            "total_rows": int(len(df)),
            "total_groups": total_groups,
            "returned_groups": len(records),
            "truncated": total_groups > len(records),
            "execution_time_ms": round(execution_time, 3),
        },
        "warnings": warnings,
    }