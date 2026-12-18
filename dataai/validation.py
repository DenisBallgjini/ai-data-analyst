"""Dataset-aware semantic validation for DataAI analysis plans."""

import re

import pandas as pd

from dataai.analysis import (
    AnalysisError,
    GENERAL_OPERATIONS,
    validate_column,
    validate_numeric_column,
)

from dataai.anomaly import validate_anomaly_request
from dataai.conditional import Clarify, explicit_filters, local_request, requested_bounds
from dataai.correlation import validate_correlation_request
from dataai.filtering import validate_filters
from dataai.intent import inspect_intent
from dataai.profiling import detect_column_type
from dataai.schemas import AnalysisPlan
from dataai.requirements import extract
from dataai.compose import compile_query
from dataai.comparison import quarter_request
from dataai.trends import validate_trend_request


# --------------------------------------------------
# Validation exceptions
# --------------------------------------------------

class SemanticValidationError(ValueError):
    """Raised when an analysis plan conflicts with the dataset."""


# --------------------------------------------------
# Filter grounding
# --------------------------------------------------

def validate_filter_grounding(
    question: str,
    filters: list[dict],
) -> None:
    """Reject filter values unsupported by the user's question."""

    normalized_question = question.casefold()

    for condition in filters:

        value = condition["value"]

        if isinstance(value, bool):
            expected = "true" if value else "false"

            if not re.search(
                rf"\b{expected}\b",
                normalized_question,
            ):
                raise SemanticValidationError(
                    "A boolean filter was not explicitly requested."
                )

        elif isinstance(value, str):

            normalized_value = value.strip().casefold()

            if not re.search(
                rf"(?<!\w){re.escape(normalized_value)}(?!\w)",
                normalized_question,
            ):
                raise SemanticValidationError(
                    "A text or date filter value does not appear "
                    "in the user's question."
                )

        elif isinstance(value, (int, float)):

            numeric_values = re.findall(
                r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w|\.\d)",
                normalized_question.replace(",", ""),
            )

            if not any(
                float(number) == float(value)
                for number in numeric_values
            ):
                raise SemanticValidationError(
                    "A numerical filter value does not appear "
                    "in the user's question."
                )


# --------------------------------------------------
# Aggregate validation
# --------------------------------------------------

def validate_aggregate(
    df: pd.DataFrame,
    arguments: dict,
) -> None:
    """Validate aggregation dimensions, metrics and filters."""

    group_by = arguments["group_by"]
    metric = arguments["metric"]
    operation = arguments["operation"]

    validate_column(df, group_by)
    validate_column(df, metric)

    if operation != "count":
        validate_numeric_column(df, metric)

    group_type = detect_column_type(df[group_by])

    if group_type == "empty":
        raise SemanticValidationError(
            "Cannot group by an empty column."
        )

    filters = arguments.get("filters", [])

    for condition in filters:

        if (
            condition["column"] == group_by
            and condition["operator"] == "eq"
        ):
            raise SemanticValidationError(
                "The grouping column is restricted to one value. "
                "Choose the entity being compared as the grouping "
                "column instead of the filtering column."
            )


# --------------------------------------------------
# Describe validation
# --------------------------------------------------

def validate_describe(
    df: pd.DataFrame,
    arguments: dict,
) -> None:
    """Validate descriptive statistical requests."""

    column = arguments["column"]
    operation = arguments["operation"]

    validate_column(df, column)

    if (
        operation not in GENERAL_OPERATIONS
        and operation != "summary"
    ):
        validate_numeric_column(df, column)


# --------------------------------------------------
# Main semantic validator
# --------------------------------------------------

def validate_analysis_plan(
    plan: AnalysisPlan,
    df: pd.DataFrame,
    question: str,
) -> AnalysisPlan:
    """Validate a structured analysis plan against the dataset."""

    if not isinstance(plan, AnalysisPlan):
        raise SemanticValidationError(
            "A structured analysis plan is required."
        )

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise SemanticValidationError(
            "A non-empty dataset is required."
        )

    if not plan.is_executable:
        return plan

    tool = plan.tool_name
    arguments = plan.get_arguments()

    metadata = {
        str(column): detect_column_type(df[column])
        for column in df.columns
    }

    try:
        composed = compile_query(question, df, metadata)
        if composed or tool == "query":
            if composed != plan:
                raise SemanticValidationError("The plan did not preserve all requested steps.")
            return plan
        required = local_request(question, metadata)
    except Clarify as exc:
        raise SemanticValidationError(str(exc)) from exc
    if required or tool in {"rate", "monthly_mean", "count_rows"}:
        if required != plan.plan:
            raise SemanticValidationError("The plan does not match the requested comparison.")
        return plan

    if not quarter_request(question):
        try:
            extract(question, df, metadata).check(tool, arguments)
        except Clarify as exc:
            raise SemanticValidationError(str(exc)) from exc

    filters = arguments.get("filters", [])
    for name, value in explicit_filters(question, metadata):
        if not any(f["column"] == name and f["operator"] == "eq"
                   and str(f["value"]).casefold() == str(value) for f in filters):
            raise SemanticValidationError(f"Keep the requested {name} filter.")
    for name, op, value in requested_bounds(question, metadata):
        if not any(f["operator"] == op and f["value"] == value
                   and (not name or f["column"] == name) for f in filters):
            raise SemanticValidationError("Preserve the exact threshold and its inclusive or exclusive boundary.")

    intent = inspect_intent(question, metadata)

    if intent.ambiguous_ranking:
        raise SemanticValidationError(
            "The requested ranking requires a measurable criterion."
        )

    if intent.conflicting_intervals:
        raise SemanticValidationError(
            "Choose one time interval for the analysis."
        )

    try:

        filters = arguments.get("filters")

        if filters:

            validate_filters(df, filters)

            validate_filter_grounding(
                question,
                filters,
            )

        if tool == "describe":

            validate_describe(df, arguments)

        elif tool == "aggregate":

            validate_aggregate(df, arguments)

        elif tool == "filter":

            sort_by = arguments.get("sort_by")

            if sort_by is not None:
                validate_column(df, sort_by)

        elif tool == "trend":

            validate_trend_request(
                df,
                arguments["date_column"],
                arguments["metric"],
                arguments["interval"],
                arguments["operation"],
            )

            if (
                intent.interval is not None
                and arguments["interval"] != intent.interval
            ):
                raise SemanticValidationError(
                    f"The requested interval is '{intent.interval}'."
                )

        elif tool == "correlation":

            validate_correlation_request(
                df,
                arguments["column_x"],
                arguments["column_y"],
            )

        elif tool == "anomaly":

            validate_anomaly_request(
                df,
                arguments["column"],
                arguments["direction"],
                arguments["limit"],
            )

        else:

            raise SemanticValidationError(
                "Unsupported analytical tool."
            )

    except AnalysisError as exc:

        raise SemanticValidationError(
            str(exc)
        ) from exc

    return plan