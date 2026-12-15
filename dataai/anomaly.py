"""Deterministic statistical outlier detection for DataAI."""

import json
import math
import time

import numpy as np
import pandas as pd

from config import (
    DEFAULT_RESULT_LIMIT,
    IQR_MULTIPLIER,
    MAX_RESULT_ROWS,
)

from dataai.analysis import (
    AnalysisError,
    validate_numeric_column,
)

from dataai.profiling import safe_number


# --------------------------------------------------
# Anomaly detection configuration
# --------------------------------------------------

MIN_ANOMALY_OBSERVATIONS = 4

ANOMALY_DIRECTIONS = {
    "both",
    "upper",
    "lower",
}


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def validate_anomaly_request(
    df: pd.DataFrame,
    column: str,
    direction: str,
    limit: int,
) -> None:
    """Validate an anomaly detection request."""

    validate_numeric_column(df, column)

    if (
        not isinstance(direction, str)
        or direction not in ANOMALY_DIRECTIONS
    ):
        raise AnalysisError(
            "Direction must be 'both', 'upper' or 'lower'."
        )

    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
    ):
        raise AnalysisError(
            "Result limit must be an integer."
        )

    if not 1 <= limit <= MAX_RESULT_ROWS:
        raise AnalysisError(
            f"Result limit must be between 1 and "
            f"{MAX_RESULT_ROWS}."
        )


# --------------------------------------------------
# Numerical preparation
# --------------------------------------------------

def prepare_anomaly_data(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Return finite numerical observations."""

    values = df[column].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    values = values.dropna()

    if len(values) < MIN_ANOMALY_OBSERVATIONS:
        raise AnalysisError(
            "Anomaly detection requires at least "
            f"{MIN_ANOMALY_OBSERVATIONS} valid observations."
        )

    if values.nunique() < 2:
        raise AnalysisError(
            f"Column '{column}' contains no variation."
        )

    return values


# --------------------------------------------------
# Interquartile range calculation
# --------------------------------------------------

def calculate_iqr_bounds(
    values: pd.Series,
) -> dict:
    """Calculate quartiles and statistical outlier boundaries."""

    q1 = float(values.quantile(0.25))
    median = float(values.median())
    q3 = float(values.quantile(0.75))

    iqr = q3 - q1

    if not math.isfinite(iqr):
        raise AnalysisError(
            "Unable to calculate a finite interquartile range."
        )

    if iqr <= 0:
        raise AnalysisError(
            "The interquartile range is zero. "
            "IQR-based anomaly detection is unreliable "
            "for this column."
        )

    lower_bound = q1 - IQR_MULTIPLIER * iqr
    upper_bound = q3 + IQR_MULTIPLIER * iqr

    if not all(
        math.isfinite(value)
        for value in [
            q1,
            median,
            q3,
            lower_bound,
            upper_bound,
        ]
    ):
        raise AnalysisError(
            "The calculated outlier boundaries are invalid."
        )

    return {
        "q1": q1,
        "median": median,
        "q3": q3,
        "iqr": iqr,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "multiplier": IQR_MULTIPLIER,
    }


# --------------------------------------------------
# Outlier classification
# --------------------------------------------------

def classify_outlier(
    value: float,
    lower_bound: float,
    upper_bound: float,
) -> str:
    """Classify an observation relative to its IQR boundaries."""

    if value < lower_bound:
        return "lower"

    if value > upper_bound:
        return "upper"

    return "normal"


def calculate_outlier_distance(
    value: float,
    lower_bound: float,
    upper_bound: float,
    iqr: float,
) -> float:
    """Calculate distance beyond the nearest boundary in IQR units."""

    if value > upper_bound:
        return (value - upper_bound) / iqr

    if value < lower_bound:
        return (lower_bound - value) / iqr

    return 0.0


# --------------------------------------------------
# Tool 06 — Anomaly detection
# --------------------------------------------------

def anomaly(
    df: pd.DataFrame,
    column: str,
    direction: str = "both",
    limit: int = DEFAULT_RESULT_LIMIT,
) -> dict:
    """Detect numerical outliers using the IQR method."""

    start_time = time.perf_counter()

    validate_anomaly_request(
        df,
        column,
        direction,
        limit,
    )

    # Use positional indexes to preserve original row references.
    working_df = df.reset_index(drop=True)

    values = prepare_anomaly_data(
        working_df,
        column,
    )

    bounds = calculate_iqr_bounds(values)

    lower_bound = bounds["lower_bound"]
    upper_bound = bounds["upper_bound"]
    iqr = bounds["iqr"]

    total_rows = len(working_df)
    valid_rows = len(values)
    excluded_rows = total_rows - valid_rows

    warnings = []

    if excluded_rows > 0:
        warnings.append(
            f"{excluded_rows:,} missing or non-finite "
            "observations were excluded."
        )

    if valid_rows < 30:
        warnings.append(
            "The dataset contains relatively few observations. "
            "Interpret outlier boundaries with caution."
        )

    # Identify upper and lower outliers independently.
    lower_mask = values < lower_bound
    upper_mask = values > upper_bound

    lower_count = int(lower_mask.sum())
    upper_count = int(upper_mask.sum())

    total_outliers = lower_count + upper_count

    if direction == "upper":
        selected_mask = upper_mask

    elif direction == "lower":
        selected_mask = lower_mask

    else:
        selected_mask = lower_mask | upper_mask

    selected_values = values[selected_mask]

    matched_outliers = len(selected_values)

    outlier_percentage = (
        total_outliers / valid_rows
    ) * 100

    matched_percentage = (
        matched_outliers / valid_rows
    ) * 100

    if matched_outliers == 0:
        warnings.append(
            "No statistical outliers were detected "
            "for the requested direction."
        )

    # Rank observations by distance beyond the IQR boundaries.
    distances = selected_values.map(
        lambda value: calculate_outlier_distance(
            float(value),
            lower_bound,
            upper_bound,
            iqr,
        )
    )

    ranked_indices = distances.sort_values(
        ascending=False,
        kind="stable",
    ).head(limit).index

    selected_records = working_df.loc[
        ranked_indices
    ]

    # Convert records to JSON-compatible values.
    raw_records = json.loads(
        selected_records.to_json(
            orient="records",
            date_format="iso",
            double_precision=15,
        )
    )

    records = []

    for row_index, record in zip(
        ranked_indices,
        raw_records,
    ):

        value = float(values.loc[row_index])

        classification = classify_outlier(
            value,
            lower_bound,
            upper_bound,
        )

        distance = float(distances.loc[row_index])

        records.append({
            "row_number": int(row_index) + 1,
            "value": safe_number(value),
            "direction": classification,
            "distance_iqr": safe_number(distance),
            "record": record,
        })

    warnings.append(
        "Statistical outliers are unusual observations. "
        "They do not automatically indicate fraud, "
        "errors or invalid transactions."
    )

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "tool": "anomaly",
        "method": "iqr",
        "column": column,
        "direction": direction,
        "limit": limit,
        "result": records,
        "statistics": {
            "minimum": safe_number(values.min()),
            "q1": safe_number(bounds["q1"]),
            "median": safe_number(bounds["median"]),
            "q3": safe_number(bounds["q3"]),
            "maximum": safe_number(values.max()),
            "iqr": safe_number(iqr),
            "lower_bound": safe_number(lower_bound),
            "upper_bound": safe_number(upper_bound),
            "multiplier": IQR_MULTIPLIER,
        },
        "summary": {
            "total_outliers": int(total_outliers),
            "upper_outliers": upper_count,
            "lower_outliers": lower_count,
            "normal_observations": int(
                valid_rows - total_outliers
            ),
            "outlier_percentage": round(
                outlier_percentage,
                4,
            ),
            "matched_outliers": int(matched_outliers),
            "matched_percentage": round(
                matched_percentage,
                4,
            ),
        },
        "metadata": {
            "total_rows": int(total_rows),
            "valid_rows": int(valid_rows),
            "excluded_rows": int(excluded_rows),
            "returned_rows": len(records),
            "truncated": matched_outliers > len(records),
            "execution_time_ms": round(execution_time, 3),
        },
        "warnings": warnings,
    }