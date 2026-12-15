"""Integration tests for DataAI analytical workflows."""

import json
from unittest.mock import patch

import pandas as pd
import pytest

from dataai.analysis import aggregate, describe

from dataai.correlation import correlation

from dataai.insights import (
    build_findings,
    generate_insights,
)

from dataai.llm import (
    LLMConnectionError,
    LLMResponse,
    LLMTimeoutError,
)

from dataai.pipeline import (
    PipelineError,
    analyze_question,
    execute_plan,
    initialize_dataset,
)

from dataai.profiling import prepare_dataset
from dataai.reporting import generate_report
from dataai.schemas import AnalysisPlan
from dataai.trends import trend

from dataai.visualization import generate_visualization


# --------------------------------------------------
# Fixtures
# --------------------------------------------------

@pytest.fixture
def dataset():

    source = pd.DataFrame({
        "order_id": [
            "A1", "A2", "A3", "A4", "A5", "A6"
        ],
        "product": [
            "Laptop", "Mouse", "Laptop",
            "Tablet", "Mouse", "Tablet",
        ],
        "region": [
            "Germany", "Germany", "France",
            "Germany", "Italy", "Italy",
        ],
        "revenue": [
            1000.0, 50.0, 1200.0,
            400.0, 100.0, 500.0,
        ],
        "profit": [
            300.0, 20.0, 350.0,
            120.0, 35.0, 160.0,
        ],
        "order_date": [
            "2025-01-01",
            "2025-01-15",
            "2025-02-01",
            "2025-02-15",
            "2025-03-01",
            "2025-03-15",
        ],
    })

    return prepare_dataset(source)


def mock_response(payload):

    return LLMResponse(
        content=json.dumps(payload),
        model="llama3.2:3b",
        prompt_tokens=100,
        generated_tokens=30,
        total_tokens=130,
        inference_time_ms=1000,
        model_load_time_ms=0,
        tokens_per_second=25,
        finish_reason="stop",
    )


# --------------------------------------------------
# Dataset initialization
# --------------------------------------------------

def test_dataset_initialization():

    content = (
        b"Product,Revenue\n"
        b"Laptop,1000\n"
        b"Mouse,50\n"
    )

    df, profile = initialize_dataset(
        "sales.csv",
        content,
    )

    assert df.shape == (2, 2)
    assert profile["overview"]["rows"] == 2


# --------------------------------------------------
# End-to-end execution
# --------------------------------------------------

@patch("dataai.planner.generate_structured")
def test_full_describe_pipeline(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response({
        "plan": {
            "tool": "describe",
            "column": "revenue",
            "operation": "sum",
        }
    })

    response = analyze_question(
        "What is our total revenue?",
        df,
        profile,
    )

    assert response["status"] == "success"
    assert response["tool"] == "describe"
    assert response["analysis"]["result"]["value"] == 3250
    assert response["metrics"]["total_tokens"] == 130
    assert response["analysis_id"]
    assert response["activity"]

    json.dumps(response, allow_nan=False)


@patch("dataai.planner.generate_structured")
def test_full_aggregation_pipeline(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response({
        "plan": {
            "tool": "aggregate",
            "group_by": "product",
            "metric": "revenue",
            "operation": "sum",
            "limit": 3,
        }
    })

    response = analyze_question(
        "Which three products generated the most revenue?",
        df,
        profile,
    )

    assert response["status"] == "success"

    first = response["analysis"]["result"][0]

    assert first["group_value"] == "Laptop"
    assert first["metric_value"] == 2200


@patch("dataai.planner.generate_structured")
def test_full_filtered_aggregation(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response({
        "plan": {
            "tool": "aggregate",
            "group_by": "product",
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

    response = analyze_question(
        "Compare product revenue in Germany.",
        df,
        profile,
    )

    assert response["status"] == "success"

    assert (
        response["analysis"]["metadata"]["matched_rows"]
        == 3
    )

    assert (
        response["analysis"]["result"][0]["metric_value"]
        == 1000
    )


@patch("dataai.planner.generate_structured")
def test_full_trend_pipeline(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response({
        "plan": {
            "tool": "trend",
            "date_column": "order_date",
            "metric": "revenue",
            "interval": "monthly",
        }
    })

    response = analyze_question(
        "Compare monthly revenue.",
        df,
        profile,
    )

    assert response["status"] == "success"

    records = response["analysis"]["result"]

    assert len(records) == 3
    assert records[0]["metric_value"] == 1050
    assert records[1]["metric_value"] == 1600
    assert records[2]["metric_value"] == 600


def test_clarification_pipeline(dataset):

    df, profile = dataset

    response = analyze_question(
        "Which product is the best?",
        df,
        profile,
    )

    assert response["status"] == "clarification"
    assert response["analysis"] is None
    assert response["metrics"]["inference_attempts"] == 0


@patch("dataai.planner.generate_structured")
def test_unsupported_pipeline(mock_llm, dataset):

    df, profile = dataset

    mock_llm.return_value = mock_response({
        "plan": {
            "tool": "unsupported",
            "message": "Forecasting is unsupported.",
        }
    })

    response = analyze_question(
        "Predict next year's revenue.",
        df,
        profile,
    )

    assert response["status"] == "unsupported"
    assert response["analysis"] is None


def test_non_executable_plan_rejection(dataset):

    df, _ = dataset

    plan = AnalysisPlan.model_validate({
        "plan": {
            "tool": "clarify",
            "message": "Which metric?",
        }
    })

    with pytest.raises(PipelineError):

        execute_plan(
            plan,
            df,
            "Which metric?",
        )


# --------------------------------------------------
# Error handling
# --------------------------------------------------

@patch("dataai.planner.generate_structured")
def test_model_connection_failure(mock_llm, dataset):

    df, profile = dataset

    mock_llm.side_effect = LLMConnectionError(
        "Offline"
    )

    response = analyze_question(
        "Calculate total revenue.",
        df,
        profile,
    )

    assert response["status"] == "error"
    assert response["error_code"] == "MODEL_UNAVAILABLE"


@patch("dataai.planner.generate_structured")
def test_model_timeout(mock_llm, dataset):

    df, profile = dataset

    mock_llm.side_effect = LLMTimeoutError(
        "Timeout"
    )

    response = analyze_question(
        "Calculate total revenue.",
        df,
        profile,
    )

    assert response["status"] == "error"
    assert response["error_code"] == "MODEL_TIMEOUT"


def test_empty_question(dataset):

    df, profile = dataset

    response = analyze_question("", df, profile)

    assert response["status"] == "error"
    assert response["error_code"] == "PLANNING_ERROR"


def test_empty_dataset():

    response = analyze_question(
        "Calculate revenue.",
        pd.DataFrame(),
        {},
    )

    assert response["status"] == "error"


# --------------------------------------------------
# Visualization generation
# --------------------------------------------------

def test_bar_chart(dataset):

    df, _ = dataset

    analysis = aggregate(
        df,
        "product",
        "revenue",
    )

    chart = generate_visualization(analysis, df)

    assert chart["type"] == "bar"
    assert chart["data"][0]["orientation"] == "h"
    assert chart["data"][0]["x"][0] == 2200

    json.dumps(chart, allow_nan=False)


def test_line_chart(dataset):

    df, _ = dataset

    analysis = trend(
        df,
        "order_date",
        "revenue",
    )

    chart = generate_visualization(analysis, df)

    assert chart["type"] == "line"
    assert len(chart["data"][0]["x"]) == 3

    json.dumps(chart, allow_nan=False)


def test_scatter_chart(dataset):

    df, _ = dataset

    analysis = correlation(
        df,
        "revenue",
        "profit",
    )

    chart = generate_visualization(analysis, df)

    assert chart["type"] == "scatter"
    assert len(chart["data"][0]["x"]) == 6

    json.dumps(chart, allow_nan=False)


def test_histogram_chart(dataset):

    df, _ = dataset

    analysis = describe(
        df,
        "revenue",
        "summary",
    )

    chart = generate_visualization(analysis, df)

    assert chart["type"] == "histogram"
    assert sum(chart["data"][0]["y"]) == 6

    json.dumps(chart, allow_nan=False)


def test_single_metric_without_chart(dataset):

    df, _ = dataset

    analysis = describe(
        df,
        "revenue",
        "mean",
    )

    assert generate_visualization(
        analysis,
        df,
    ) is None


# --------------------------------------------------
# Grounded insights
# --------------------------------------------------

def test_deterministic_findings(dataset):

    df, _ = dataset

    analysis = describe(
        df,
        "revenue",
        "sum",
    )

    findings = build_findings(analysis)

    assert findings
    assert "3,250" in findings[0].text


def test_insights_without_ai(dataset):

    df, _ = dataset

    analysis = aggregate(
        df,
        "product",
        "revenue",
    )

    insights = generate_insights(
        "Rank products by revenue.",
        analysis,
        use_ai=False,
    )

    assert insights["mode"] == "deterministic"
    assert insights["findings"]


@patch("dataai.insights.generate_structured")
def test_ai_finding_selection(mock_llm, dataset):

    df, _ = dataset

    analysis = aggregate(
        df,
        "product",
        "revenue",
    )

    mock_llm.return_value = mock_response({
        "finding_ids": ["F1", "F2"]
    })

    insights = generate_insights(
        "Rank products by revenue.",
        analysis,
    )

    assert insights["mode"] == "ai_selected"
    assert len(insights["findings"]) == 2


@patch("dataai.insights.generate_structured")
def test_unknown_finding_fallback(mock_llm, dataset):

    df, _ = dataset

    analysis = aggregate(
        df,
        "product",
        "revenue",
    )

    mock_llm.return_value = mock_response({
        "finding_ids": ["F999"]
    })

    insights = generate_insights(
        "Rank products by revenue.",
        analysis,
    )

    assert insights["mode"] == "deterministic_fallback"
    assert insights["findings"]


@patch("dataai.insights.generate_structured")
def test_insight_model_failure_fallback(mock_llm, dataset):

    df, _ = dataset

    analysis = aggregate(
        df,
        "product",
        "revenue",
    )

    mock_llm.side_effect = LLMConnectionError(
        "Offline"
    )

    insights = generate_insights(
        "Rank products by revenue.",
        analysis,
    )

    assert insights["mode"] == "deterministic_fallback"


# --------------------------------------------------
# HTML report generation
# --------------------------------------------------

def test_html_report(dataset):

    df, profile = dataset

    analysis = describe(
        df,
        "revenue",
        "sum",
    )

    response = {
        "status": "success",
        "question": "What is total revenue?",
        "analysis_id": "test-001",
        "analysis": analysis,
        "warnings": [],
        "metrics": {},
        "plan": {
            "tool": "describe",
            "column": "revenue",
        },
    }

    report = generate_report(
        response,
        "sales.csv",
        profile,
    )

    assert "<!DOCTYPE html>" in report
    assert "DataAI" in report
    assert "sales.csv" in report
    assert "3,250" in report


def test_report_html_escaping(dataset):

    df, profile = dataset

    analysis = describe(
        df,
        "revenue",
        "sum",
    )

    response = {
        "status": "success",
        "question": "<b>Untrusted input</b>",
        "analysis": analysis,
        "warnings": [],
    }

    report = generate_report(
        response,
        "<b>dataset</b>.csv",
        profile,
    )

    assert "<b>Untrusted input</b>" not in report
    assert "&lt;b&gt;Untrusted input&lt;/b&gt;" in report
    assert "&lt;b&gt;dataset&lt;/b&gt;" in report


def test_unsuccessful_report_rejected():

    with pytest.raises(ValueError):

        generate_report(
            {"status": "error"},
            "sales.csv",
            {},
        )