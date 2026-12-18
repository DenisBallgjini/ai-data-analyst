"""End-to-end AI analytical execution pipeline for DataAI."""

import json
import time
from datetime import datetime, timezone
from uuid import uuid4

import pandas as pd

from dataai.analysis import (
    AnalysisError,
    aggregate,
    describe,
)

from dataai.anomaly import anomaly
from dataai.correlation import correlation
from dataai.relational import execute_query
from dataai.crosscheck import check_answer
from dataai.semantics import resolve

from dataai.conditional import Clarify, calculate_monthly, calculate_rate
from dataai.comparison import explain_quarters, quarter_request
from dataai.filtering import (
    FilterEngine,
    matched_frame,
    filtered_describe,
    filter_data,
    filtered_aggregate,
)

from dataai.ingestion import load_dataset

from dataai.llm import (
    LLMBusyError,
    LLMConnectionError,
    LLMError,
    LLMTimeoutError,
)

from dataai.planner import (
    PlanningError,
    generate_plan,
)

from dataai.profiling import prepare_dataset

from dataai.schemas import AnalysisPlan

from dataai.sql_engine import SQLEngineError

from dataai.trends import trend

from dataai.validation import (
    SemanticValidationError,
    validate_analysis_plan,
)


# --------------------------------------------------
# Pipeline exceptions
# --------------------------------------------------

class PipelineError(RuntimeError):
    """Raised when the analytical pipeline cannot complete."""


# --------------------------------------------------
# Supported analytical tools
# --------------------------------------------------

SUPPORTED_TOOLS = frozenset({
    "query",
    "rate", "monthly_mean", "count_rows",
    "describe",
    "aggregate",
    "filter",
    "trend",
    "correlation",
    "anomaly",
})


# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def generate_analysis_id() -> str:
    """Generate a unique identifier for an analysis request."""

    return uuid4().hex


def current_timestamp() -> str:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(timezone.utc).isoformat()


def elapsed_time_ms(start_time: float) -> float:
    """Calculate elapsed execution time in milliseconds."""

    return round(
        (time.perf_counter() - start_time) * 1000,
        3,
    )


def validate_json_result(result: dict) -> None:
    """Ensure analytical results can be serialized safely."""

    try:
        json.dumps(
            result,
            allow_nan=False,
        )

    except (TypeError, ValueError, OverflowError) as exc:

        raise PipelineError(
            "The analytical result contains unsupported values."
        ) from exc


# --------------------------------------------------
# Controlled tool execution
# --------------------------------------------------

def execute_plan(
    plan: AnalysisPlan,
    df: pd.DataFrame,
    question: str,
) -> dict:
    """Execute one approved analytical tool."""

    if not isinstance(plan, AnalysisPlan):
        raise PipelineError(
            "A validated analysis plan is required."
        )

    if not plan.is_executable:
        raise PipelineError(
            "Clarification and unsupported plans cannot be executed."
        )

    tool = plan.tool_name

    if tool not in SUPPORTED_TOOLS:
        raise PipelineError(
            "The requested analytical tool is not supported."
        )

    # Revalidate at the execution boundary.
    validate_analysis_plan(
        plan=plan,
        df=df,
        question=question,
    )

    arguments = plan.get_arguments()

    original = df
    subset_filters = None
    if tool in {"correlation", "anomaly"} and arguments.get("filters"):
        subset_filters = arguments.pop("filters")
        source_rows = len(df)
        df = matched_frame(df, subset_filters)

    if tool == "query":
        result = execute_query(df, plan.plan)
    elif tool == "count_rows":
        with FilterEngine(df) as engine:
            count = engine.count_conditions(**arguments)
        result = {
            "tool": tool, "result": {"value": count}, "operation": "count", "column": "rows",
            "comparison": [f"{count:,} of {len(df):,} rows matched. Each row was counted once."],
            "metadata": {"source_rows": len(df), "matched_rows": count}, "warnings": [],
            **arguments,
        }
    elif tool == "rate":
        result = calculate_rate(df, plan.plan)
    elif tool == "monthly_mean":
        result = calculate_monthly(df, plan.plan)
    elif tool == "describe":

        calculate = filtered_describe if arguments.get("filters") else describe
        result = calculate(
            df=df,
            **arguments,
        )

    elif tool == "aggregate":

        if arguments.get("filters"):

            result = filtered_aggregate(
                df=df,
                **arguments,
            )

        else:

            result = aggregate(
                df=df,
                **arguments,
            )

    elif tool == "filter":

        result = filter_data(
            df=df,
            **arguments,
        )

    elif tool == "trend":

        result = trend(
            df=df,
            **arguments,
        )

        comparison = quarter_request(question)
        if comparison and result["interval"] == "quarterly" and not arguments.get("filters"):
            dimension = comparison[3]
            if not dimension and "region" in df and df.region.nunique() <= 50:
                dimension = "region"
            result["comparison"] = explain_quarters(df, result, dimension)

    elif tool == "correlation":

        result = correlation(
            df=df,
            **arguments,
        )

    elif tool == "anomaly":

        result = anomaly(
            df=df,
            **arguments,
        )

    else:

        raise PipelineError(
            "No execution handler exists for this tool."
        )

    if subset_filters:
        result["filters"] = subset_filters
        result["metadata"].update(source_rows=source_rows, matched_rows=len(df))
    if not isinstance(result, dict):
        raise PipelineError(
            "The analytical tool returned an invalid result."
        )

    if result.get("tool") != tool:
        raise PipelineError(
            "The analytical result does not match the selected tool."
        )

    if "result" not in result:
        raise PipelineError(
            "The analytical result is missing required data."
        )

    check_answer(original, result)
    if tool == "query":
        result["bindings"] = resolve(question, original.columns).bindings
    validate_json_result(result)

    return result


# --------------------------------------------------
# Analysis activity descriptions
# --------------------------------------------------

def build_activity(
    stage: str,
    message: str,
    duration_ms: float | None = None,
) -> dict:
    """Create a structured analysis activity entry."""

    return {
        "stage": stage,
        "message": message,
        "duration_ms": duration_ms,
        "timestamp": current_timestamp(),
    }


def describe_execution(
    tool: str,
    arguments: dict,
) -> str:
    """Generate a deterministic description of an operation."""

    if tool == "describe":

        return (
            f"Calculated {arguments['operation']} "
            f"for {arguments['column']}."
        )

    if tool == "aggregate":

        return (
            f"Calculated {arguments['operation']} "
            f"of {arguments['metric']} grouped by "
            f"{arguments['group_by']}."
        )

    if tool == "filter":

        count = len(arguments.get("filters", []))

        return (
            f"Filtered dataset using {count} condition(s)."
        )

    if tool == "trend":

        return (
            f"Calculated {arguments['interval']} "
            f"{arguments['operation']} of "
            f"{arguments['metric']}."
        )

    if tool == "correlation":

        return (
            f"Calculated Pearson correlation between "
            f"{arguments['column_x']} and "
            f"{arguments['column_y']}."
        )

    if tool == "anomaly":

        return (
            f"Performed IQR outlier detection "
            f"on {arguments['column']}."
        )

    if tool == "rate":
        return f"Computed matched / eligible separately by {arguments['group_by']}."
    if tool == "monthly_mean":
        return f"Computed monthly means of {arguments['metric']}."
    if tool == "query":
        return "Compared eligible group sizes and values from DuckDB and Pandas before ranking."
    return "Analytical operation completed."


# --------------------------------------------------
# Standardized response construction
# --------------------------------------------------

def build_pipeline_response(
    analysis_id: str,
    timestamp: str,
    question: str,
    status: str,
    start_time: float,
    activity: list[dict],
    plan: AnalysisPlan | None = None,
    result: dict | None = None,
    message: str | None = None,
    planning_metrics: dict | None = None,
    execution_time_ms: float = 0.0,
    error_code: str | None = None,
) -> dict:
    """Build a consistent response for every pipeline outcome."""

    planning_metrics = planning_metrics or {}

    warnings = []

    if result is not None:

        warnings = result.get(
            "warnings",
            [],
        )

    response = {
        "analysis_id": analysis_id,
        "timestamp": timestamp,
        "status": status,
        "question": question,
        "tool": (
            plan.tool_name
            if plan is not None
            else None
        ),
        "plan": (
            plan.plan.model_dump()
            if plan is not None
            else None
        ),
        "analysis": result,
        "message": message,
        "error_code": error_code,
        "warnings": warnings,
        "activity": activity,
        "metrics": {
            "total_time_ms": elapsed_time_ms(start_time),
            "planning_time_ms": planning_metrics.get(
                "planning_time_ms",
                0.0,
            ),
            "execution_time_ms": execution_time_ms,
            "inference_attempts": planning_metrics.get(
                "attempts",
                0,
            ),
            "retries": planning_metrics.get(
                "retries",
                0,
            ),
            "prompt_tokens": planning_metrics.get(
                "total_prompt_tokens",
                0,
            ),
            "generated_tokens": planning_metrics.get(
                "total_generated_tokens",
                0,
            ),
            "total_tokens": planning_metrics.get(
                "total_tokens",
                0,
            ),
            "inference_requests": planning_metrics.get(
                "inference_requests",
                [],
            ),
        },
    }

    validate_json_result(response)

    return response


# --------------------------------------------------
# Main natural language analysis pipeline
# --------------------------------------------------

def analyze_question(
    question: str,
    df: pd.DataFrame,
    profile: dict,
) -> dict:
    """Translate a question into a validated analytical result."""

    start_time = time.perf_counter()

    analysis_id = generate_analysis_id()
    timestamp = current_timestamp()

    activity = []

    plan = None
    planning_metrics = {}
    execution_time = 0.0

    safe_question = (
        question.strip()
        if isinstance(question, str)
        else ""
    )

    try:

        if not isinstance(df, pd.DataFrame) or df.empty:
            raise PlanningError(
                "Please upload a valid dataset before analysis."
            )

        if not isinstance(profile, dict):
            raise PlanningError(
                "A valid dataset profile is required."
            )

        activity.append(
            build_activity(
                "received",
                "Analysis question received.",
            )
        )

        # --------------------------------------------------
        # Stage 1 — AI planning
        # --------------------------------------------------

        planning_result = generate_plan(
            question=question,
            profile=profile,
            df=df,
        )

        plan = planning_result.plan

        planning_metrics = planning_result.metrics()

        activity.append(
            build_activity(
                "planning",
                f"Selected analytical decision: {plan.tool_name}.",
                planning_result.planning_time_ms,
            )
        )

        # --------------------------------------------------
        # Stage 2 — Non-executable decisions
        # --------------------------------------------------

        if not plan.is_executable:

            if plan.tool_name == "clarify":

                status = "clarification"

                activity.append(
                    build_activity(
                        "clarification",
                        "Additional information is required.",
                    )
                )

            else:

                status = "unsupported"

                activity.append(
                    build_activity(
                        "unsupported",
                        "The requested operation is unsupported.",
                    )
                )

            return build_pipeline_response(
                analysis_id=analysis_id,
                timestamp=timestamp,
                question=safe_question,
                status=status,
                start_time=start_time,
                activity=activity,
                plan=plan,
                message=plan.plan.message,
                planning_metrics=planning_metrics,
            )

        # --------------------------------------------------
        # Stage 3 — Validated execution
        # --------------------------------------------------

        activity.append(
            build_activity(
                "validation",
                "Analytical arguments passed validation.",
            )
        )

        execution_start = time.perf_counter()

        result = execute_plan(
            plan=plan,
            df=df,
            question=safe_question,
        )

        execution_time = elapsed_time_ms(
            execution_start
        )

        activity.append(
            build_activity(
                "execution",
                describe_execution(
                    plan.tool_name,
                    plan.get_arguments(),
                ),
                execution_time,
            )
        )

        # --------------------------------------------------
        # Stage 4 — Successful response
        # --------------------------------------------------

        activity.append(
            build_activity(
                "completed",
                "Analysis completed successfully.",
            )
        )

        return build_pipeline_response(
            analysis_id=analysis_id,
            timestamp=timestamp,
            question=safe_question,
            status="success",
            start_time=start_time,
            activity=activity,
            plan=plan,
            result=result,
            planning_metrics=planning_metrics,
            execution_time_ms=execution_time,
        )

    # --------------------------------------------------
    # Controlled error handling
    # --------------------------------------------------

    except Clarify as exc:
        return build_pipeline_response(
            analysis_id=analysis_id, timestamp=timestamp, question=safe_question,
            status="clarification", start_time=start_time, activity=activity,
            plan=plan, message=str(exc), planning_metrics=planning_metrics,
        )

    except LLMBusyError:

        error_code = "MODEL_BUSY"

        message = (
            "The local AI model is currently processing "
            "another request. Please try again shortly."
        )

    except LLMConnectionError:

        error_code = "MODEL_UNAVAILABLE"

        message = (
            "Unable to connect to the local AI model. "
            "Please make sure Ollama is running."
        )

    except LLMTimeoutError:

        error_code = "MODEL_TIMEOUT"

        message = (
            "The local AI model took too long to respond. "
            "Please try again."
        )

    except LLMError:

        error_code = "MODEL_ERROR"

        message = (
            "The local AI model could not complete "
            "the analysis request."
        )

    except PlanningError as exc:

        error_code = "PLANNING_ERROR"

        message = str(exc)

    except SemanticValidationError as exc:

        error_code = "VALIDATION_ERROR"

        message = str(exc)

    except (AnalysisError, SQLEngineError):

        error_code = "ANALYSIS_ERROR"

        message = (
            "The requested calculation could not be completed "
            "with the available data. Check the selected "
            "columns, filters and calculation requirements."
        )

    except PipelineError:

        error_code = "PIPELINE_ERROR"

        message = (
            "The analysis could not produce a valid result."
        )

    activity.append(
        build_activity(
            "error",
            message,
        )
    )

    return build_pipeline_response(
        analysis_id=analysis_id,
        timestamp=timestamp,
        question=safe_question,
        status="error",
        start_time=start_time,
        activity=activity,
        plan=plan,
        message=message,
        planning_metrics=planning_metrics,
        execution_time_ms=execution_time,
        error_code=error_code,
    )


# --------------------------------------------------
# Dataset initialization
# --------------------------------------------------

def initialize_dataset(
    filename: str,
    content: bytes,
) -> tuple[pd.DataFrame, dict]:
    """Load, validate, prepare and profile an uploaded dataset."""

    df = load_dataset(
        filename=filename,
        content=content,
    )

    prepared_df, profile = prepare_dataset(df)

    return prepared_df, profile