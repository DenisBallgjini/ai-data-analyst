"""Deterministic Pearson correlation analysis for DataAI."""

import math
import time

import numpy as np
import pandas as pd

from dataai.analysis import (
    AnalysisError,
    validate_numeric_column,
)


# --------------------------------------------------
# Correlation configuration
# --------------------------------------------------

MIN_CORRELATION_PAIRS = 3

MAX_SCATTER_POINTS = 500

SCATTER_RANDOM_SEED = 42


# --------------------------------------------------
# Correlation interpretation
# --------------------------------------------------

def classify_strength(coefficient: float) -> str:
    """Classify correlation strength using descriptive thresholds."""

    magnitude = abs(coefficient)

    if magnitude >= 0.90:
        return "very strong"

    if magnitude >= 0.70:
        return "strong"

    if magnitude >= 0.50:
        return "moderate"

    if magnitude >= 0.30:
        return "weak"

    return "negligible"


def classify_direction(coefficient: float) -> str:
    """Determine the direction of a linear relationship."""

    if math.isclose(
        coefficient,
        0.0,
        abs_tol=1e-12,
    ):
        return "none"

    if coefficient > 0:
        return "positive"

    return "negative"


# --------------------------------------------------
# Input validation
# --------------------------------------------------

def validate_correlation_request(
    df: pd.DataFrame,
    column_x: str,
    column_y: str,
) -> None:
    """Validate the columns selected for correlation analysis."""

    validate_numeric_column(df, column_x)
    validate_numeric_column(df, column_y)

    if column_x == column_y:
        raise AnalysisError(
            "Correlation analysis requires two different columns."
        )


# --------------------------------------------------
# Numerical data preparation
# --------------------------------------------------

def prepare_correlation_data(
    df: pd.DataFrame,
    column_x: str,
    column_y: str,
) -> pd.DataFrame:
    """Prepare complete, finite numerical observation pairs."""

    validate_correlation_request(
        df,
        column_x,
        column_y,
    )

    pairs = df[[column_x, column_y]].copy()

    pairs = pairs.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    pairs = pairs.dropna()

    if len(pairs) < MIN_CORRELATION_PAIRS:
        raise AnalysisError(
            "Correlation analysis requires at least "
            f"{MIN_CORRELATION_PAIRS} valid observation pairs."
        )

    if pairs[column_x].nunique() < 2:
        raise AnalysisError(
            f"Column '{column_x}' has no variation. "
            "Correlation cannot be calculated."
        )

    if pairs[column_y].nunique() < 2:
        raise AnalysisError(
            f"Column '{column_y}' has no variation. "
            "Correlation cannot be calculated."
        )

    return pairs


# --------------------------------------------------
# Scatter plot data
# --------------------------------------------------

def generate_scatter_points(
    pairs: pd.DataFrame,
    column_x: str,
    column_y: str,
) -> list[dict]:
    """Generate a bounded, reproducible scatter plot sample."""

    if len(pairs) > MAX_SCATTER_POINTS:

        sample = pairs.sample(
            n=MAX_SCATTER_POINTS,
            random_state=SCATTER_RANDOM_SEED,
        )

    else:
        sample = pairs

    return [
        {
            "x": float(x),
            "y": float(y),
        }
        for x, y in sample[
            [column_x, column_y]
        ].itertuples(index=False, name=None)
    ]


# --------------------------------------------------
# Tool 05 — Pearson correlation
# --------------------------------------------------

def correlation(
    df: pd.DataFrame,
    column_x: str,
    column_y: str,
) -> dict:
    """Calculate Pearson correlation between two numeric columns."""

    start_time = time.perf_counter()

    pairs = prepare_correlation_data(
        df,
        column_x,
        column_y,
    )

    total_rows = len(df)
    valid_pairs = len(pairs)
    excluded_rows = total_rows - valid_pairs

    warnings = []

    if excluded_rows > 0:
        warnings.append(
            f"{excluded_rows:,} rows were excluded because "
            "one or both selected values were missing "
            "or non-finite."
        )

    if valid_pairs < 30:
        warnings.append(
            "The number of valid observations is small. "
            "Interpret the correlation with caution."
        )

    coefficient = float(
        pairs[column_x].corr(
            pairs[column_y],
            method="pearson",
        )
    )

    if not math.isfinite(coefficient):
        raise AnalysisError(
            "The correlation calculation did not produce "
            "a finite result."
        )

    # Protect against tiny floating-point boundary errors.
    coefficient = max(
        -1.0,
        min(1.0, coefficient),
    )

    coefficient_display = round(coefficient, 6)

    strength = classify_strength(coefficient_display)

    direction = classify_direction(coefficient_display)

    scatter_points = generate_scatter_points(
        pairs,
        column_x,
        column_y,
    )

    sampled = valid_pairs > MAX_SCATTER_POINTS

    if sampled:
        warnings.append(
            f"The scatter plot displays a reproducible sample "
            f"of {MAX_SCATTER_POINTS:,} observations. "
            f"The correlation uses all {valid_pairs:,} valid pairs."
        )

    warnings.append(
        "Correlation measures linear association "
        "and does not establish causation."
    )

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "tool": "correlation",
        "method": "pearson",
        "column_x": column_x,
        "column_y": column_y,
        "result": {
            "coefficient": coefficient_display,
            "strength": strength,
            "direction": direction,
        },
        "scatter_points": scatter_points,
        "metadata": {
            "total_rows": int(total_rows),
            "valid_pairs": int(valid_pairs),
            "excluded_rows": int(excluded_rows),
            "scatter_point_count": len(scatter_points),
            "sampled": sampled,
            "execution_time_ms": round(execution_time, 3),
        },
        "warnings": warnings,
    }