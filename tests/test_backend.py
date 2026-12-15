"""Automated tests for the deterministic DataAI backend."""

from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from config import (
    MAX_COLUMNS,
    MAX_FILE_SIZE_BYTES,
)

from dataai.ingestion import (
    DatasetValidationError,
    load_dataset,
)

from dataai.profiling import (
    detect_column_type,
    prepare_dataset,
)

from dataai.analysis import (
    AnalysisError,
    aggregate,
    describe,
)

from dataai.sql_engine import (
    DataEngine,
    SQLEngineError,
)

from dataai.filtering import (
    filter_data,
    filtered_aggregate,
)

from dataai.trends import (
    calculate_change,
    trend,
)

from dataai.correlation import correlation
from dataai.anomaly import anomaly


# --------------------------------------------------
# Test fixtures
# --------------------------------------------------

@pytest.fixture(scope="module")
def dataset():

    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "sales_data.csv"
    )

    df = load_dataset(
        path.name,
        path.read_bytes(),
    )

    return prepare_dataset(df)


@pytest.fixture(scope="module")
def df(dataset):
    return dataset[0]


@pytest.fixture(scope="module")
def profile(dataset):
    return dataset[1]


# --------------------------------------------------
# Dataset ingestion
# --------------------------------------------------

def test_csv_ingestion(df):

    assert df.shape == (10000, 12)


def test_excel_ingestion():

    source = pd.DataFrame({
        "Product": ["Laptop", "Mouse"],
        "Revenue": [1200, 50],
    })

    buffer = BytesIO()

    source.to_excel(
        buffer,
        index=False,
        engine="openpyxl",
    )

    result = load_dataset(
        "sales.xlsx",
        buffer.getvalue(),
    )

    assert result.shape == (2, 2)
    assert result["revenue"].sum() == 1250


def test_column_normalization():

    content = b"Product Name,Total Revenue\nLaptop,1000\n"

    result = load_dataset("sales.csv", content)

    assert list(result.columns) == [
        "product_name",
        "total_revenue",
    ]


@pytest.mark.parametrize(
    "filename,content",
    [
        ("empty.csv", b""),
        ("test.txt", b"hello"),
        ("duplicate.csv", b"price,price\n1,2\n"),
        ("broken.csv", b"name,price\nLaptop,1,2\n"),
        ("header.csv", b"name,price\n"),
        ("broken.xlsx", b"invalid workbook"),
        ("encoding.csv", b"name,price\n\xff,1\n"),
        ("missing.csv", b"name,,price\nLaptop,1,2\n"),
        ("emptyrows.csv", b"name,price\n,\n"),
    ],
)
def test_invalid_dataset_rejection(filename, content):

    with pytest.raises(DatasetValidationError):

        load_dataset(filename, content)


def test_file_size_limit():

    content = b"x" * (MAX_FILE_SIZE_BYTES + 1)

    with pytest.raises(DatasetValidationError):

        load_dataset("large.csv", content)


def test_column_limit():

    header = ",".join(
        f"column_{i}"
        for i in range(MAX_COLUMNS + 1)
    )

    with pytest.raises(DatasetValidationError):

        load_dataset(
            "wide.csv",
            header.encode(),
        )


# --------------------------------------------------
# Dataset profiling
# --------------------------------------------------

def test_dataset_overview(profile):

    overview = profile["overview"]

    assert overview["rows"] == 10000
    assert overview["columns"] == 12
    assert overview["missing_values"] == 500
    assert overview["duplicate_rows"] == 0
    assert overview["completeness_percentage"] == 99.58


def test_type_distribution(profile):

    assert profile["type_distribution"] == {
        "identifier": 1,
        "datetime": 1,
        "categorical": 3,
        "numeric": 7,
    }


def test_preview_size(profile):

    assert len(profile["preview"]) == 10


def test_datetime_conversion(df):

    assert pd.api.types.is_datetime64_any_dtype(
        df["order_date"]
    )


@pytest.mark.parametrize(
    "column,expected",
    [
        ("order_id", "identifier"),
        ("order_date", "datetime"),
        ("product", "categorical"),
        ("revenue", "numeric"),
    ],
)
def test_semantic_classification(df, column, expected):

    assert detect_column_type(df[column]) == expected


# --------------------------------------------------
# Descriptive statistics
# --------------------------------------------------

@pytest.mark.parametrize(
    "column,operation,expected",
    [
        ("revenue", "sum", 9915771.63),
        ("profit", "sum", 3177927.21),
        ("revenue", "mean", 991.5772),
        ("revenue", "median", 427.45),
        ("revenue", "min", 18.74),
        ("revenue", "max", 76499.24),
        ("product", "unique", 16),
        ("region", "unique", 8),
        ("customer_rating", "missing", 500),
        ("customer_rating", "count", 9500),
    ],
)
def test_descriptive_statistics(
    df,
    column,
    operation,
    expected,
):

    result = describe(df, column, operation)

    assert result["result"]["value"] == pytest.approx(
        expected,
        abs=0.0001,
        rel=0,
    )


@pytest.mark.parametrize(
    "column,operation",
    [
        ("product", "mean"),
        ("region", "median"),
        ("order_id", "sum"),
        ("unknown", "mean"),
        ("revenue", "unsupported"),
    ],
)
def test_invalid_descriptive_requests(
    df,
    column,
    operation,
):

    with pytest.raises(AnalysisError):

        describe(df, column, operation)


# --------------------------------------------------
# DuckDB restrictions
# --------------------------------------------------

def test_duckdb_security_settings(df):

    with DataEngine(df) as engine:

        settings = engine.security_settings()

        assert settings["external_access"] is False
        assert settings["extension_installation"] is False
        assert settings["extension_loading"] is False
        assert settings["configuration_locked"] is True
        assert settings["threads"] == 2


def test_duckdb_row_count(df):

    with DataEngine(df) as engine:

        assert engine.row_count() == 10000


def test_duckdb_parameterized_filter(df):

    with DataEngine(df) as engine:

        assert engine.count_matching(
            "region",
            "Germany",
        ) == 2499


def test_duckdb_connection_cleanup(df):

    with DataEngine(df) as engine:

        assert engine.closed is False

    assert engine.closed is True

    with pytest.raises(SQLEngineError):

        engine.row_count()


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, 1000, True, "10"],
)
def test_invalid_sql_limits(df, limit):

    with DataEngine(df) as engine:

        with pytest.raises(SQLEngineError):

            engine.preview(limit)


def test_unknown_sql_column(df):

    with DataEngine(df) as engine:

        with pytest.raises(SQLEngineError):

            engine.select_columns(["unknown_column"])


def test_duplicate_sql_columns(df):

    with DataEngine(df) as engine:

        with pytest.raises(SQLEngineError):

            engine.select_columns(
                ["region", "region"]
            )


# --------------------------------------------------
# Aggregation
# --------------------------------------------------

@pytest.mark.parametrize(
    "operation",
    ["sum", "mean", "count", "min", "max", "median"],
)
def test_aggregation_matches_pandas(df, operation):

    response = aggregate(
        df,
        group_by="region",
        metric="revenue",
        operation=operation,
        limit=8,
    )

    expected = df.groupby("region")["revenue"].agg(
        operation
    )

    assert len(response["result"]) == len(expected)

    for row in response["result"]:

        value = expected.loc[row["group_value"]]

        assert row["metric_value"] == pytest.approx(
            value,
            abs=0.0001,
            rel=0,
        )


def test_aggregation_ranking(df):

    response = aggregate(
        df,
        "product",
        "revenue",
        limit=5,
    )

    values = [
        row["metric_value"]
        for row in response["result"]
    ]

    assert len(values) == 5
    assert values == sorted(values, reverse=True)
    assert response["metadata"]["truncated"] is True
    assert response["metadata"]["total_groups"] == 16


def test_aggregation_missing_values(df):

    response = aggregate(
        df,
        "region",
        "customer_rating",
        operation="mean",
        limit=8,
    )

    assert sum(
        row["valid_count"]
        for row in response["result"]
    ) == 9500

    assert response["warnings"]


# --------------------------------------------------
# Filtering
# --------------------------------------------------

def test_case_insensitive_filter(df):

    response = filter_data(
        df,
        filters=[
            {
                "column": "region",
                "operator": "eq",
                "value": "germany",
            }
        ],
    )

    assert response["metadata"]["matched_rows"] == 2499


def test_multiple_filters(df):

    response = filter_data(
        df,
        filters=[
            {
                "column": "region",
                "operator": "eq",
                "value": "Germany",
            },
            {
                "column": "product",
                "operator": "eq",
                "value": "Laptop",
            },
        ],
    )

    expected = df[
        (df["region"] == "Germany")
        & (df["product"] == "Laptop")
    ]

    assert (
        response["metadata"]["matched_rows"]
        == len(expected)
    )


def test_empty_filter_result(df):

    response = filter_data(
        df,
        filters=[
            {
                "column": "revenue",
                "operator": "gt",
                "value": 999999999,
            }
        ],
    )

    assert response["result"] == []
    assert response["warnings"]


def test_conditional_aggregation(df):

    response = filtered_aggregate(
        df,
        filters=[
            {
                "column": "region",
                "operator": "eq",
                "value": "Germany",
            }
        ],
        group_by="product",
        metric="revenue",
        limit=5,
    )

    expected = (
        df[df["region"] == "Germany"]
        .groupby("product")["revenue"]
        .sum()
        .nlargest(5)
    )

    actual = [
        row["group_value"]
        for row in response["result"]
    ]

    assert actual == expected.index.tolist()

    for row in response["result"]:

        assert row["metric_value"] == pytest.approx(
            expected.loc[row["group_value"]],
            abs=0.0001,
            rel=0,
        )


# --------------------------------------------------
# Time-series calculations
# --------------------------------------------------

@pytest.mark.parametrize(
    "interval,periods",
    [
        ("monthly", 24),
        ("quarterly", 8),
        ("yearly", 2),
    ],
)
def test_time_series(df, interval, periods):

    response = trend(
        df,
        "order_date",
        "revenue",
        interval=interval,
    )

    assert len(response["result"]) == periods

    total = sum(
        row["metric_value"]
        for row in response["result"]
    )

    assert total == pytest.approx(
        9915771.63,
        abs=0.01,
        rel=0,
    )


@pytest.mark.parametrize(
    "current,previous,expected",
    [
        (120, 100, (20.0, 20.0)),
        (80, 100, (-20.0, -20.0)),
        (100, 0, (100.0, None)),
        (100, None, (None, None)),
        (100, 100, (0.0, 0.0)),
    ],
)
def test_percentage_change(current, previous, expected):

    assert calculate_change(
        current,
        previous,
    ) == expected


def test_missing_calendar_period():

    source = pd.DataFrame({
        "date": pd.to_datetime([
            "2025-01-01",
            "2025-03-01",
            "2025-04-01",
        ]),
        "revenue": [100, 200, 250],
    })

    response = trend(
        source,
        "date",
        "revenue",
    )

    assert response["metadata"]["missing_periods"] == 1

    assert (
        response["result"][1]["percentage_change"]
        is None
    )

    assert response["result"][2]["percentage_change"] == 25


# --------------------------------------------------
# Correlation
# --------------------------------------------------

@pytest.mark.parametrize(
    "x,y,expected",
    [
        ([1, 2, 3], [2, 4, 6], 1.0),
        ([1, 2, 3], [6, 4, 2], -1.0),
        ([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4], 0.0),
    ],
)
def test_known_correlations(x, y, expected):

    source = pd.DataFrame({
        "x": x,
        "y": y,
    })

    result = correlation(source, "x", "y")

    assert result["result"]["coefficient"] == pytest.approx(
        expected,
        abs=0.000001,
    )


def test_correlation_missing_values(df):

    result = correlation(
        df,
        "customer_rating",
        "revenue",
    )

    assert result["metadata"]["valid_pairs"] == 9500
    assert result["metadata"]["excluded_rows"] == 500


def test_reproducible_scatter_sampling(df):

    first = correlation(df, "revenue", "profit")
    second = correlation(df, "revenue", "profit")

    assert len(first["scatter_points"]) == 500

    assert (
        first["scatter_points"]
        == second["scatter_points"]
    )


def test_constant_correlation_rejected():

    source = pd.DataFrame({
        "x": [1, 1, 1, 1],
        "y": [2, 3, 4, 5],
    })

    with pytest.raises(AnalysisError):

        correlation(source, "x", "y")


# --------------------------------------------------
# Anomaly detection
# --------------------------------------------------

def test_revenue_iqr(df):

    response = anomaly(df, "revenue")

    stats = response["statistics"]

    assert stats["iqr"] == pytest.approx(1009.96)
    assert stats["upper_bound"] == pytest.approx(2714.88)
    assert stats["lower_bound"] == pytest.approx(-1324.96)


def test_injected_bulk_orders(df):

    response = anomaly(
        df,
        "quantity",
        direction="upper",
        limit=100,
    )

    expected = set(
        df.loc[df["quantity"] >= 30, "order_id"]
    )

    detected = {
        row["record"]["order_id"]
        for row in response["result"]
    }

    assert len(expected) == 50
    assert detected == expected


def test_known_outliers():

    source = pd.DataFrame({
        "value": [
            -100, 10, 11, 12, 13,
            14, 15, 16, 17, 18, 100,
        ]
    })

    response = anomaly(source, "value")

    assert response["summary"]["total_outliers"] == 2
    assert response["summary"]["upper_outliers"] == 1
    assert response["summary"]["lower_outliers"] == 1


def test_zero_iqr_rejected():

    source = pd.DataFrame({
        "value": [1, 1, 1, 1, 1, 1, 100],
    })

    with pytest.raises(AnalysisError):

        anomaly(source, "value")