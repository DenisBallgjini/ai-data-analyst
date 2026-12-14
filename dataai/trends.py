"""Deterministic time-series analysis for DataAI."""

import math
import time

import pandas as pd

from config import MAX_RESULT_ROWS

from dataai.analysis import (
    AnalysisError,
    validate_column,
    validate_numeric_column,
)

from dataai.filtering import FilterEngine

from dataai.profiling import (
    detect_column_type,
    safe_number,
)

from dataai.sql_engine import SQLEngineError


# --------------------------------------------------
# Supported time intervals
# --------------------------------------------------

TIME_INTERVALS = {
    "daily": "day",
    "weekly": "week",
    "monthly": "month",
    "quarterly": "quarter",
    "yearly": "year",
}


PERIOD_FREQUENCIES = {
    "daily": "D",
    "weekly": "W-SUN",
    "monthly": "M",
    "quarterly": "Q-DEC",
    "yearly": "Y-DEC",
}


# --------------------------------------------------
# Supported aggregation operations
# --------------------------------------------------

TREND_OPERATIONS = {
    "sum": "SUM",
    "mean": "AVG",
    "count": "COUNT",
    "min": "MIN",
    "max": "MAX",
    "median": "MEDIAN",
}


# --------------------------------------------------
# Trend validation
# --------------------------------------------------

def validate_trend_request(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    interval: str,
    operation: str,
) -> None:
    """Validate a time-series analysis request."""

    validate_column(df, date_column)
    validate_column(df, metric)

    if date_column == metric:
        raise AnalysisError(
            "Date and metric columns must be different."
        )

    if detect_column_type(df[date_column]) != "datetime":
        raise AnalysisError(
            f"Column '{date_column}' is not a datetime column."
        )

    if (
        not isinstance(interval, str)
        or interval not in TIME_INTERVALS
    ):
        raise AnalysisError(
            "Unsupported time interval. Choose daily, weekly, "
            "monthly, quarterly or yearly."
        )

    if (
        not isinstance(operation, str)
        or operation not in TREND_OPERATIONS
    ):
        raise AnalysisError(
            f"Unsupported trend operation: '{operation}'."
        )

    if operation != "count":
        validate_numeric_column(df, metric)


# --------------------------------------------------
# Restricted SQL time-series engine
# --------------------------------------------------

class TrendEngine(FilterEngine):
    """Extend the filtering engine with time-series queries."""

    def calculate_trend(
        self,
        date_column: str,
        metric: str,
        interval: str = "monthly",
        operation: str = "sum",
        filters: list[dict] | None = None,
    ) -> pd.DataFrame:
        """Aggregate dataset records into chronological periods."""

        validate_trend_request(
            self._dataframe,
            date_column,
            metric,
            interval,
            operation,
        )

        quoted_date = self._quote_column(date_column)
        quoted_metric = self._quote_column(metric)

        sql_interval = TIME_INTERVALS[interval]
        sql_operation = TREND_OPERATIONS[operation]

        conditions = [
            f"{quoted_date} IS NOT NULL"
        ]

        parameters = []

        if filters is not None:

            where_clause, filter_parameters = (
                self._build_conditions(filters)
            )

            conditions.append(f"({where_clause})")
            parameters.extend(filter_parameters)

        combined_conditions = " AND ".join(conditions)

        query = f"""
            SELECT
                DATE_TRUNC(
                    '{sql_interval}',
                    {quoted_date}
                ) AS period_start,
                {sql_operation}({quoted_metric}) AS metric_value,
                COUNT(*) AS record_count,
                COUNT({quoted_metric}) AS valid_count
            FROM dataset
            WHERE {combined_conditions}
            GROUP BY 1
            ORDER BY 1 ASC
            LIMIT ?
        """

        result = self._execute(
            query,
            parameters + [MAX_RESULT_ROWS + 1],
        )

        if len(result) > MAX_RESULT_ROWS:
            raise AnalysisError(
                f"The analysis contains more than "
                f"{MAX_RESULT_ROWS} periods. Choose a larger "
                "time interval or apply date filters."
            )

        return result


# --------------------------------------------------
# Period formatting
# --------------------------------------------------

def format_period(
    timestamp: pd.Timestamp,
    interval: str,
) -> str:
    """Generate a readable label for a time period."""

    if interval == "daily":
        return timestamp.strftime("%Y-%m-%d")

    if interval == "weekly":
        return f"Week of {timestamp.strftime('%Y-%m-%d')}"

    if interval == "monthly":
        return timestamp.strftime("%Y-%m")

    if interval == "quarterly":
        return f"{timestamp.year}-Q{timestamp.quarter}"

    if interval == "yearly":
        return str(timestamp.year)

    raise AnalysisError(
        f"Unsupported interval: '{interval}'."
    )


def consecutive_periods(
    previous: pd.Timestamp,
    current: pd.Timestamp,
    interval: str,
) -> bool:
    """Check whether two calendar periods are consecutive."""

    frequency = PERIOD_FREQUENCIES[interval]

    previous_period = previous.to_period(frequency)
    current_period = current.to_period(frequency)

    return current_period.ordinal - previous_period.ordinal == 1


# --------------------------------------------------
# Period-over-period calculations
# --------------------------------------------------

def calculate_change(
    current: float | int | None,
    previous: float | int | None,
) -> tuple[float | None, float | None]:
    """Calculate absolute and percentage change."""

    if current is None or previous is None:
        return None, None

    absolute_change = current - previous

    if previous == 0:
        return safe_number(absolute_change), None

    percentage_change = (
        absolute_change / previous
    ) * 100

    return (
        safe_number(absolute_change),
        safe_number(percentage_change),
    )


# --------------------------------------------------
# Tool 04 — Time-series analysis
# --------------------------------------------------

def trend(
    df: pd.DataFrame,
    date_column: str,
    metric: str,
    interval: str = "monthly",
    operation: str = "sum",
    filters: list[dict] | None = None,
) -> dict:
    """Perform chronological analysis of a dataset metric."""

    start_time = time.perf_counter()

    validate_trend_request(
        df,
        date_column,
        metric,
        interval,
        operation,
    )

    warnings = []

    try:
        with TrendEngine(df) as engine:

            if filters is not None:
                matched_rows = engine.matching_count(filters)
            else:
                matched_rows = len(df)

            result_df = engine.calculate_trend(
                date_column=date_column,
                metric=metric,
                interval=interval,
                operation=operation,
                filters=filters,
            )

    except SQLEngineError as exc:
        raise AnalysisError(str(exc)) from exc

    if result_df.empty:
        raise AnalysisError(
            "No valid dated records are available "
            "for this time-series analysis."
        )

    analyzed_rows = int(
        result_df["record_count"].sum()
    )

    valid_rows = int(
        result_df["valid_count"].sum()
    )

    missing_dates = matched_rows - analyzed_rows
    missing_metrics = analyzed_rows - valid_rows

    if missing_dates > 0:
        warnings.append(
            f"{missing_dates:,} records were excluded "
            "because their dates are missing."
        )

    if missing_metrics > 0:
        warnings.append(
            f"{missing_metrics:,} missing metric values "
            "were excluded from calculations."
        )

    records = []

    previous_timestamp = None
    previous_value = None

    missing_periods = 0
    zero_baselines = 0

    for row in result_df.itertuples(index=False):

        timestamp = pd.Timestamp(row.period_start)

        if pd.isna(row.metric_value):
            current_value = None

        elif operation == "count":
            current_value = int(row.metric_value)

        else:
            current_value = float(row.metric_value)

            if not math.isfinite(current_value):
                raise AnalysisError(
                    "The trend calculation produced "
                    "a non-finite value."
                )

        absolute_change = None
        percentage_change = None

        if previous_timestamp is not None:

            if consecutive_periods(
                previous_timestamp,
                timestamp,
                interval,
            ):

                absolute_change, percentage_change = (
                    calculate_change(
                        current_value,
                        previous_value,
                    )
                )

                if (
                    previous_value == 0
                    and current_value is not None
                ):
                    zero_baselines += 1

            else:
                frequency = PERIOD_FREQUENCIES[interval]

                gap = (
                    timestamp.to_period(frequency).ordinal
                    - previous_timestamp.to_period(frequency).ordinal
                    - 1
                )

                missing_periods += max(0, gap)

        if operation == "count":
            displayed_value = current_value
        else:
            displayed_value = safe_number(current_value)

        records.append({
            "period": format_period(timestamp, interval),
            "period_start": timestamp.date().isoformat(),
            "metric_value": displayed_value,
            "record_count": int(row.record_count),
            "valid_count": int(row.valid_count),
            "absolute_change": absolute_change,
            "percentage_change": percentage_change,
        })

        previous_timestamp = timestamp
        previous_value = current_value

    if missing_periods > 0:
        warnings.append(
            f"{missing_periods} calendar periods have no records. "
            "Changes across gaps were not calculated."
        )

    if zero_baselines > 0:
        warnings.append(
            f"{zero_baselines} percentage changes were undefined "
            "because the previous value was zero."
        )

    valid_records = [
        record
        for record in records
        if record["metric_value"] is not None
    ]

    if not valid_records:
        raise AnalysisError(
            "No valid metric values are available."
        )

    highest = max(
        valid_records,
        key=lambda record: record["metric_value"],
    )

    lowest = min(
        valid_records,
        key=lambda record: record["metric_value"],
    )

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "tool": "trend",
        "date_column": date_column,
        "metric": metric,
        "interval": interval,
        "operation": operation,
        "filters": filters or [],
        "result": records,
        "summary": {
            "highest_period": highest["period"],
            "highest_value": highest["metric_value"],
            "lowest_period": lowest["period"],
            "lowest_value": lowest["metric_value"],
        },
        "metadata": {
            "total_rows": int(len(df)),
            "matched_rows": int(matched_rows),
            "analyzed_rows": analyzed_rows,
            "valid_rows": valid_rows,
            "period_count": len(records),
            "missing_periods": missing_periods,
            "execution_time_ms": round(execution_time, 3),
        },
        "warnings": warnings,
    }