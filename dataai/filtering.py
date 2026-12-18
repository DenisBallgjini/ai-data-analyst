"""Controlled filtering and conditional analysis for DataAI."""

import json
import math
import time
from datetime import date

import pandas as pd

from config import (
    DEFAULT_RESULT_LIMIT,
    MAX_FILTERS,
)

from dataai.analysis import (
    AnalysisError,
    aggregate,
    describe,
    validate_column,
)

from dataai.profiling import detect_column_type

from dataai.sql_engine import (
    DataEngine,
    SQLEngineError,
)


# --------------------------------------------------
# Supported filter operators
# --------------------------------------------------

FILTER_OPERATORS = {
    "eq": "=",
    "ne": "!=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}


TEXT_OPERATORS = {
    "eq",
    "ne",
    "contains",
}


NUMERIC_OPERATORS = {
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
}


SORT_DIRECTIONS = {
    "ascending": "ASC",
    "descending": "DESC",
}


# --------------------------------------------------
# Filter validation
# --------------------------------------------------

def validate_filters(
    df: pd.DataFrame,
    filters: list[dict],
) -> list[dict]:
    """Validate analytical filter conditions."""

    if not isinstance(filters, list) or not filters:
        raise AnalysisError(
            "At least one filter condition is required."
        )

    if len(filters) > MAX_FILTERS:
        raise AnalysisError(
            f"A maximum of {MAX_FILTERS} filters is supported."
        )

    validated = []

    for condition in filters:

        if not isinstance(condition, dict):
            raise AnalysisError(
                "Each filter must be a dictionary."
            )

        required_keys = {"column", "operator", "value"}

        if set(condition) != required_keys:
            raise AnalysisError(
                "Each filter must contain exactly "
                "'column', 'operator' and 'value'."
            )

        column = condition["column"]
        operator = condition["operator"]
        value = condition["value"]

        validate_column(df, column)

        if not isinstance(operator, str):
            raise AnalysisError(
                "Filter operator must be a string."
            )

        column_type = detect_column_type(df[column])

        if column_type == "empty":
            raise AnalysisError(
                f"Column '{column}' contains no usable values."
            )

        if value is None:
            raise AnalysisError(
                "Missing filter values are not supported."
            )

        if column_type == "numeric":

            if operator not in NUMERIC_OPERATORS:
                raise AnalysisError(
                    f"Operator '{operator}' is invalid "
                    f"for numeric column '{column}'."
                )

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise AnalysisError(
                    f"Column '{column}' requires a numerical value."
                )

            try:
                finite = math.isfinite(float(value))
            except OverflowError:
                finite = False

            if not finite:
                raise AnalysisError(
                    "Filter values must be finite numbers."
                )

        elif column_type == "datetime":

            if operator not in NUMERIC_OPERATORS:
                raise AnalysisError(
                    f"Operator '{operator}' is invalid "
                    "for a datetime column."
                )

            if not isinstance(value, str):
                raise AnalysisError(
                    "Date filters require YYYY-MM-DD format."
                )

            try:
                parsed_date = date.fromisoformat(value)

                if parsed_date.isoformat() != value:
                    raise ValueError

            except ValueError as exc:
                raise AnalysisError(
                    "Invalid date. Use YYYY-MM-DD format."
                ) from exc

        elif column_type == "boolean":

            if operator not in {"eq", "ne"}:
                raise AnalysisError(
                    "Boolean columns only support eq and ne."
                )

            if not isinstance(value, bool):
                raise AnalysisError(
                    "Boolean columns require True or False."
                )

        else:

            if operator not in TEXT_OPERATORS:
                raise AnalysisError(
                    f"Operator '{operator}' is invalid "
                    f"for column '{column}'."
                )

            if not isinstance(value, str) or not value.strip():
                raise AnalysisError(
                    f"Column '{column}' requires a text value."
                )

            if len(value) > 250:
                raise AnalysisError(
                    "Text filter values cannot exceed 250 characters."
                )

            value = value.strip()

        validated.append({
            "column": column,
            "operator": operator,
            "value": value,
            "column_type": column_type,
        })

    return validated


# --------------------------------------------------
# Restricted SQL filtering engine
# --------------------------------------------------

class FilterEngine(DataEngine):
    """Extend DataEngine with controlled filtering operations."""

    def __init__(self, df: pd.DataFrame):
        """Initialize the filtering engine."""

        super().__init__(df)

        self._dataframe = df

    def _build_conditions(
        self,
        filters: list[dict],
    ) -> tuple[str, list]:
        """Build parameterized SQL filter conditions."""

        validated = validate_filters(
            self._dataframe,
            filters,
        )

        conditions = []
        parameters = []

        for condition in validated:

            column = self._quote_column(
                condition["column"]
            )

            operator = condition["operator"]
            value = condition["value"]
            column_type = condition["column_type"]

            if column_type in {
                "categorical",
                "text",
                "identifier",
            }:

                expression = (
                    f"LOWER(CAST({column} AS VARCHAR))"
                )

                if operator == "contains":
                    conditions.append(
                        f"CONTAINS({expression}, LOWER(?))"
                    )

                else:
                    sql_operator = FILTER_OPERATORS[operator]

                    conditions.append(
                        f"{expression} {sql_operator} LOWER(?)"
                    )

                parameters.append(value)

            elif column_type == "datetime":

                sql_operator = FILTER_OPERATORS[operator]

                conditions.append(
                    f"CAST({column} AS DATE) "
                    f"{sql_operator} CAST(? AS DATE)"
                )

                parameters.append(value)

            else:

                sql_operator = FILTER_OPERATORS[operator]

                conditions.append(
                    f"{column} {sql_operator} ?"
                )

                parameters.append(value)

        where_clause = " AND ".join(conditions)

        return where_clause, parameters

    def count_conditions(self, conditions, logic):
        """One SQL predicate per validated condition, one count per source row."""
        separator = {"and": " AND ", "or": " OR "}[logic]
        fragments = [self._build_conditions([condition]) for condition in conditions]
        predicate = separator.join(f"({sql})" for sql, _ in fragments)
        parameters = [value for _, values in fragments for value in values]
        result = self._execute(f"SELECT COUNT(*) FROM dataset WHERE {predicate}", parameters)
        return int(result.iloc[0, 0])

    def matching_count(
        self,
        filters: list[dict],
    ) -> int:
        """Count all records matching the supplied filters."""

        where_clause, parameters = (
            self._build_conditions(filters)
        )

        query = f"""
            SELECT COUNT(*) AS matching_rows
            FROM dataset
            WHERE {where_clause}
        """

        result = self._execute(query, parameters)

        return int(result.iloc[0, 0])

    def filter_rows(
        self,
        filters: list[dict],
        sort_by: str | None = None,
        sort: str = "descending",
        limit: int = DEFAULT_RESULT_LIMIT,
    ) -> pd.DataFrame:
        """Return a bounded selection of matching records."""

        where_clause, parameters = (
            self._build_conditions(filters)
        )

        limit = self._validate_limit(limit)

        if (
            not isinstance(sort, str)
            or sort not in SORT_DIRECTIONS
        ):
            raise SQLEngineError(
                "Sort direction must be ascending or descending."
            )

        order_clause = ""

        if sort_by is not None:

            quoted_column = self._quote_column(sort_by)
            direction = SORT_DIRECTIONS[sort]

            order_clause = (
                f"ORDER BY {quoted_column} "
                f"{direction} NULLS LAST"
            )

        query = f"""
            SELECT *
            FROM dataset
            WHERE {where_clause}
            {order_clause}
            LIMIT ?
        """

        return self._execute(
            query,
            parameters + [limit],
        )

    def _filtered_dataset(
        self,
        filters: list[dict],
    ) -> pd.DataFrame:
        """Return all matching records for internal calculations."""

        where_clause, parameters = (
            self._build_conditions(filters)
        )

        query = f"""
            SELECT *
            FROM dataset
            WHERE {where_clause}
        """

        return self._execute(query, parameters)


# --------------------------------------------------
# Tool 03 — Record filtering
# --------------------------------------------------

def filter_data(
    df: pd.DataFrame,
    filters: list[dict],
    sort_by: str | None = None,
    sort: str = "descending",
    limit: int = DEFAULT_RESULT_LIMIT,
) -> dict:
    """Filter dataset records and return structured results."""

    start_time = time.perf_counter()

    warnings = []

    try:
        with FilterEngine(df) as engine:

            matched_rows = engine.matching_count(filters)

            result_df = engine.filter_rows(
                filters=filters,
                sort_by=sort_by,
                sort=sort,
                limit=limit,
            )

    except SQLEngineError as exc:
        raise AnalysisError(str(exc)) from exc

    if matched_rows == 0:
        warnings.append(
            "No records matched the requested conditions."
        )

    records = json.loads(
        result_df.to_json(
            orient="records",
            date_format="iso",
            double_precision=15,
        )
    )

    execution_time = (
        time.perf_counter() - start_time
    ) * 1000

    return {
        "tool": "filter",
        "filters": filters,
        "sort_by": sort_by,
        "sort": sort,
        "limit": limit,
        "result": records,
        "metadata": {
            "total_rows": int(len(df)),
            "matched_rows": matched_rows,
            "returned_rows": len(records),
            "truncated": matched_rows > len(records),
            "execution_time_ms": round(execution_time, 3),
        },
        "warnings": warnings,
    }


# --------------------------------------------------
# Conditional aggregation
# --------------------------------------------------

def matched_frame(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    """Return all matching rows, without the preview limit."""
    with FilterEngine(df) as engine:
        subset = engine._filtered_dataset(filters)
    if subset.empty:
        raise AnalysisError("No records matched the requested conditions.")
    return subset


def filtered_describe(df, filters, **arguments):
    started = time.perf_counter()
    subset = matched_frame(df, filters)
    response = describe(subset, **arguments)
    response["filters"] = filters
    response["metadata"].update(
        source_rows=len(df), matched_rows=len(subset),
        execution_time_ms=round((time.perf_counter() - started) * 1000, 3),
    )
    return response


def filtered_aggregate(
    df: pd.DataFrame,
    filters: list[dict],
    group_by: str,
    metric: str,
    operation: str = "sum",
    sort: str = "descending",
    limit: int = DEFAULT_RESULT_LIMIT,
) -> dict:
    """Perform aggregation on a filtered dataset."""

    start_time = time.perf_counter()

    try:
        with FilterEngine(df) as engine:
            filtered_df = engine._filtered_dataset(filters)

    except SQLEngineError as exc:
        raise AnalysisError(str(exc)) from exc

    if filtered_df.empty:
        raise AnalysisError(
            "No records matched the requested conditions."
        )

    response = aggregate(
        filtered_df,
        group_by=group_by,
        metric=metric,
        operation=operation,
        sort=sort,
        limit=limit,
    )

    response["filters"] = filters

    response["metadata"]["source_rows"] = int(len(df))
    response["metadata"]["matched_rows"] = int(len(filtered_df))

    response["metadata"]["execution_time_ms"] = round(
        (time.perf_counter() - start_time) * 1000,
        3,
    )

    return response