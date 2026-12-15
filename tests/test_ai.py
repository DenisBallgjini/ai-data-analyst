"""Automated tests for DataAI planning and validation."""

import json
from unittest.mock import patch

import pandas as pd
import pytest
from pydantic import ValidationError

from dataai.intent import inspect_intent

from dataai.llm import (
    LLMResponse,
    LLMResponseError,
    _parse_ollama_response,
)

from dataai.planner import (
    PlanningError,
    build_dataset_metadata,
    build_dynamic_schema,
    generate_plan,
    validate_question,
)

from dataai.profiling import prepare_dataset

from dataai.schemas import (
    AnalysisPlan,
    get_analysis_schema,
    parse_analysis_plan,
)

from dataai.validation import (
    SemanticValidationError,
    validate_analysis_plan,
)


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def dataset():

    source = pd.DataFrame({
        "product": ["Laptop", "Mouse", "Laptop", "Tablet"],
        "region": ["Germany", "France", "Italy", "Germany"],
        "revenue": [1000.0, 50.0, 1200.0, 450.0],
        "profit": [300.0, 20.0, 400.0, 150.0],
        "order_date": [
            "2025-01-01",
            "2025-02-01",
            "2025-03-01",
            "2025-04-01",
        ],
    })

    return prepare_dataset(source)


def mock_response(payload):

    content = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload)
    )

    return LLMResponse(
        content=content,
        model="llama3.2:3b",
        prompt_tokens=100,
        generated_tokens=30,
        total_tokens=130,
        inference_time_ms=1000.0,
        model_load_time_ms=0.0,
        tokens_per_second=25.0,
        finish_reason="stop",
    )


# --------------------------------------------------
# Valid schema decisions
# --------------------------------------------------

@pytest.mark.parametrize(
    "payload",
    [
        {
            "tool": "describe",
            "column": "revenue",
        },
        {
            "tool": "aggregate",
            "group_by": "region",
            "metric": "profit",
        },
        {
            "tool": "filter",
            "filters": [
                {
                    "column": "region",
                    "operator": "eq",
                    "value": "Germany",
                }
            ],
        },
        {
            "tool": "trend",
            "date_column": "order_date",
            "metric": "revenue",
        },
        {
            "tool": "correlation",
            "column_x": "profit",
            "column_y": "revenue",
        },
        {
            "tool": "anomaly",
            "column": "profit",
        },
        {
            "tool": "clarify",
            "message": "Which metric?",
        },
        {
            "tool": "unsupported",
            "message": "Forecasting is unsupported.",
        },
    ],
)
def test_valid_ai_schemas(payload):

    result = parse_analysis_plan(
        json.dumps({"plan": payload})
    )

    assert result.tool_name == payload["tool"]


# --------------------------------------------------
# Invalid schema decisions
# --------------------------------------------------

@pytest.mark.parametrize(
    "payload",
    [
        {"tool": "unknown"},
        {"tool": "describe"},
        {"tool": "describe", "column": ""},
        {"tool": "describe", "column": "   "},
        {
            "tool": "describe",
            "column": "revenue",
            "operation": "invalid",
        },
        {
            "tool": "anomaly",
            "column": "revenue",
            "limit": 1000,
        },
        {
            "tool": "anomaly",
            "column": "revenue",
            "limit": "10",
        },
        {
            "tool": "anomaly",
            "column": "revenue",
            "limit": True,
        },
        {
            "tool": "filter",
            "filters": [],
        },
        {
            "tool": "correlation",
            "column_x": "profit",
            "column_y": "profit",
        },
        {
            "tool": "aggregate",
            "group_by": "region",
            "metric": "region",
        },
        {
            "tool": "describe",
            "column": "profit",
            "sql": "unexpected",
        },
        {
            "tool": "describe",
            "column": "profit",
            "python": "unexpected",
        },
    ],
)
def test_invalid_ai_schemas(payload):

    with pytest.raises(ValidationError):

        AnalysisPlan.model_validate({
            "plan": payload
        })


@pytest.mark.parametrize(
    "response",
    [
        "",
        "   ",
        "Plain text",
        "{",
        "{}",
        "[]",
        "null",
    ],
)
def test_malformed_ai_responses(response):

    with pytest.raises(ValueError):

        parse_analysis_plan(response)


# --------------------------------------------------
# Question validation
# --------------------------------------------------

@pytest.mark.parametrize(
    "question",
    [
        "",
        "    ",
        "???",
        None,
        123,
        "x" * 501,
    ],
)
def test_invalid_questions(question):

    with pytest.raises(PlanningError):

        validate_question(question)


def test_question_normalization():

    assert validate_question(
        "   Show revenue   "
    ) == "Show revenue"


# --------------------------------------------------
# Dynamic schema
# --------------------------------------------------

def test_dynamic_column_schema(dataset):

    df, profile = dataset

    metadata = build_dataset_metadata(profile)

    schema = build_dynamic_schema(metadata)

    allowed = schema["$defs"]["DescribePlan"][
        "properties"
    ]["column"]["enum"]

    assert set(allowed) == set(df.columns)


def test_numeric_schema_restrictions(dataset):

    _, profile = dataset

    metadata = build_dataset_metadata(profile)

    schema = build_dynamic_schema(metadata)

    allowed = schema["$defs"]["CorrelationPlan"][
        "properties"
    ]["column_x"]["enum"]

    assert set(allowed) == {"profit", "revenue"}


def test_dynamic_schema_preserves_original(dataset):

    _, profile = dataset

    original = get_analysis_schema()

    build_dynamic_schema(
        build_dataset_metadata(profile)
    )

    assert original == get_analysis_schema()


def test_explicit_interval_schema(dataset):

    _, profile = dataset

    metadata = build_dataset_metadata(profile)

    intent = inspect_intent(
        "Show quarterly revenue.",
        metadata,
    )

    schema = build_dynamic_schema(metadata, intent)

    interval = schema["$defs"]["TrendPlan"][
        "properties"
    ]["interval"]

    assert interval["enum"] == ["quarterly"]


# --------------------------------------------------
# Intent detection
# --------------------------------------------------

@pytest.mark.parametrize(
    "question,interval",
    [
        ("Show daily revenue.", "daily"),
        ("Compare weekly revenue.", "weekly"),
        ("Compare monthly profit.", "monthly"),
        ("Show profit by quarter.", "quarterly"),
        ("Compare annual sales.", "yearly"),
    ],
)
def test_interval_detection(dataset, question, interval):

    _, profile = dataset

    intent = inspect_intent(
        question,
        build_dataset_metadata(profile),
    )

    assert intent.interval == interval


def test_conflicting_intervals(dataset):

    _, profile = dataset

    intent = inspect_intent(
        "Compare monthly and quarterly revenue.",
        build_dataset_metadata(profile),
    )

    assert intent.conflicting_intervals is True


# --------------------------------------------------
# Semantic validation
# --------------------------------------------------

def test_unknown_column_rejected(dataset):

    df, _ = dataset

    plan = AnalysisPlan.model_validate({
        "plan": {
            "tool": "describe",
            "column": "unknown",
        }
    })

    with pytest.raises(SemanticValidationError):

        validate_analysis_plan(
            plan,
            df,
            "Describe the unknown column.",
        )


def test_non_numeric_calculation_rejected(dataset):

    df, _ = dataset

    plan = AnalysisPlan.model_validate({
        "plan": {
            "tool": "describe",
            "column": "product",
            "operation": "mean",
        }
    })

    with pytest.raises(SemanticValidationError):

        validate_analysis_plan(
            plan,
            df,
            "Calculate average product.",
        )


def test_invented_filter_rejected(dataset):

    df, _ = dataset

    plan = AnalysisPlan.model_validate({
        "plan": {
            "tool": "trend",
            "date_column": "order_date",
            "metric": "revenue",
            "interval": "monthly",
            "filters": [
                {
                    "column": "order_date",
                    "operator": "eq",
                    "value": "2022-01-01",
                }
            ],
        }
    })

    with pytest.raises(SemanticValidationError):

        validate_analysis_plan(
            plan,
            df,
            "Compare monthly revenue.",
        )


def test_incorrect_grouping_rejected(dataset):

    df, _ = dataset

    plan = AnalysisPlan.model_validate({
        "plan": {
            "tool": "aggregate",
            "group_by": "region",
            "metric": "revenue",
            "filters": [
                {
                    "column": "region",
                    "operator": "eq",
                    "value": "Germany",
                }
            ],
        }
    })

    with pytest.raises(SemanticValidationError):

        validate_analysis_plan(
            plan,
            df,
            "Which products generated revenue in Germany?",
        )


def test_incorrect_interval_rejected(dataset):

    df, _ = dataset

    plan = AnalysisPlan.model_validate({
        "plan": {
            "tool": "trend",
            "date_column": "order_date",
            "metric": "revenue",
            "interval": "monthly",
        }
    })

    with pytest.raises(SemanticValidationError):

        validate_analysis_plan(
            plan,
            df,
            "Show quarterly revenue.",
        )


# --------------------------------------------------
# Mocked LLM planning
# --------------------------------------------------

@patch("dataai.planner.generate_structured")
def test_successful_ai_planning(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response({
        "plan": {
            "tool": "describe",
            "column": "revenue",
            "operation": "mean",
        }
    })

    result = generate_plan(
        "What is the average revenue?",
        profile,
        df,
    )

    assert result.plan.tool_name == "describe"
    assert result.attempts == 1
    assert result.metrics()["total_tokens"] == 130

    mock_llm.assert_called_once()


@patch("dataai.planner.generate_structured")
def test_ambiguous_question_skips_llm(mock_llm, dataset):

    df, profile = dataset

    result = generate_plan(
        "Which product is the best?",
        profile,
        df,
    )

    assert result.plan.tool_name == "clarify"
    assert result.attempts == 0

    mock_llm.assert_not_called()


@patch("dataai.planner.generate_structured")
def test_structural_corrective_retry(mock_llm, dataset):

    df, profile = dataset

    mock_llm.side_effect = [
        mock_response("invalid JSON"),
        mock_response({
            "plan": {
                "tool": "describe",
                "column": "profit",
                "operation": "sum",
            }
        }),
    ]

    result = generate_plan(
        "Calculate total profit.",
        profile,
        df,
    )

    assert result.plan.tool_name == "describe"
    assert result.attempts == 2
    assert result.metrics()["retries"] == 1
    assert mock_llm.call_count == 2


@patch("dataai.planner.generate_structured")
def test_semantic_corrective_retry(mock_llm, dataset):

    df, profile = dataset

    mock_llm.side_effect = [
        mock_response({
            "plan": {
                "tool": "describe",
                "column": "unknown",
                "operation": "sum",
            }
        }),
        mock_response({
            "plan": {
                "tool": "describe",
                "column": "revenue",
                "operation": "sum",
            }
        }),
    ]

    result = generate_plan(
        "Calculate total revenue.",
        profile,
        df,
    )

    assert result.plan.plan.column == "revenue"
    assert result.attempts == 2


@patch("dataai.planner.generate_structured")
def test_retry_limit(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response(
        "invalid JSON"
    )

    result = generate_plan(
        "Calculate average revenue.",
        profile,
        df,
    )

    assert result.plan.tool_name == "clarify"
    assert result.attempts == 2
    assert mock_llm.call_count == 2


# --------------------------------------------------
# Ollama response handling
# --------------------------------------------------

def test_ollama_metrics_parsing():

    response = _parse_ollama_response(
        {
            "done": True,
            "done_reason": "stop",
            "message": {
                "content": '{"plan": {}}'
            },
            "prompt_eval_count": 100,
            "eval_count": 50,
            "eval_duration": 2_000_000_000,
            "load_duration": 500_000_000,
        },
        elapsed_ms=3000,
    )

    assert response.total_tokens == 150
    assert response.tokens_per_second == 25
    assert response.model_load_time_ms == 500


@pytest.mark.parametrize(
    "payload",
    [
        {"done": False},
        {"done": True, "done_reason": "length"},
        {"done": True, "message": {}},
        {"done": True, "message": {"content": ""}},
    ],
)
def test_invalid_ollama_response(payload):

    with pytest.raises(LLMResponseError):

        _parse_ollama_response(payload, 1000)