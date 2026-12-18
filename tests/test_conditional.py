"""Numerical, semantic and UI contract regressions on small independent examples."""
from io import BytesIO

import pytest

import app as web
from dataai.pipeline import analyze_question, execute_plan, initialize_dataset
from dataai.schemas import AnalysisPlan
from dataai.validation import SemanticValidationError

DATA = b"""rownames,year,month,origin,dep_delay,arr_delay,time_hour
1,2024,1,ABC,30,0,2024-01-01T10:00:00Z
2,2024,1,ABC,32,1,2024-01-02T10:00:00Z
3,2024,2,ABC,15,-5,2024-02-01T10:00:00Z
4,2024,3,ABC,51,,2024-03-01T10:00:00Z
5,2024,3,XYZ,35,3,2024-03-02T10:00:00Z
6,2024,3,XYZ,,-5,2024-03-03T10:00:00Z
7,2024,3,,90,0,2024-03-04T10:00:00Z
"""
QUESTION = ("For each origin airport, what percentage of flights that departed at least "
            "30 minutes late arrived on time or early (arr_delay <= 0)? Exclude missing arrival delays.")


@pytest.fixture
def dataset(monkeypatch):
    def no_inference(**kwargs):
        pytest.fail("A controlled calculation must not fall through to inference.")
    monkeypatch.setattr("dataai.planner.generate_structured", no_inference)
    return initialize_dataset("sample.csv", DATA)


@pytest.mark.parametrize("question", [
    QUESTION,
    "What percentage of flights that departed 30+ minutes late arrived on time by origin?",
    "By origin, what share of records with dep_delay >= 30 have arr_delay <= 0?",
    "Per origin, what percent of flights with departure delay at least 30 have arrival delay at most 0?",
])
def test_rate_denominator_and_boundaries(dataset, question):
    answer = analyze_question(question, *dataset)
    assert answer["status"] == "success"
    assert answer["analysis"]["result"] == [
        dict(group_value="ABC", matched=1, eligible=2, percentage=50),
        dict(group_value="XYZ", matched=0, eligible=1, percentage=0),
    ]


def test_strict_cutoff_and_zero_success(dataset):
    answer = analyze_question("By origin, what percentage of rows with dep_delay > 30 have arr_delay <= 0?", *dataset)
    assert answer["analysis"]["metadata"] == dict(eligible_rows=2, matched_rows=0, groups=2)


def test_non_flight_rate():
    df, profile = initialize_dataset("sales.csv", b"region,cost,profit\nA,5,-2\nA,10,5\nB,4,0\n")
    answer = analyze_question("By region, what percentage of orders with cost <= 5 have profit < 0?", df, profile)
    assert [r["percentage"] for r in answer["analysis"]["result"]] == [100, 0]


@pytest.mark.parametrize("question, delta", [
    ("Compare January (month 1) with March (month 3) for flights from ABC. "
     "How many minutes did average departure delay change between those months?", 20),
    ("Compare March vs January average dep_delay for origin ABC", -20),
    ("How did average departure delay for ABC change from Jan to Mar?", 20),
    ("Compare average departure delay between January and March for ABC", 20),
])
def test_change_direction(dataset, question, delta):
    answer = analyze_question(question, *dataset)
    assert answer["analysis"]["summary"]["change"] == delta


def test_order(dataset):
    result = analyze_question("Show average dep_delay by month for flights where origin is ABC, "
                              "sorted by highest average first.", *dataset)
    assert [r["mean"] for r in result["analysis"]["result"]] == [51, 31, 15]


@pytest.mark.parametrize("question", [
    "What percentage of flights recovered?",
    "By origin, what percentage of records with dep_delay > 500 have arr_delay <= 0?",
    "By origin, what percentage of records with dep_delay > 30 have arr_delay <= 0 in February?",
    "Compare Jan and April average dep_delay for origin ABC",
    "Compare January (month 2) and March average dep_delay for ABC",
    "Compare January and January average dep_delay for ABC",
])
def test_ambiguous_or_empty(dataset, question):
    assert analyze_question(question, *dataset)["status"] == "clarification"


def test_year_collision():
    data = DATA.replace(b"4,2024", b"4,2025")
    assert analyze_question("Show monthly average dep_delay for ABC",
                            *initialize_dataset("f.csv", data))["status"] == "clarification"


@pytest.mark.parametrize("question", [
    QUESTION,
    "Show flights with dep_delay at least 30",
    "Show flights from ABC with dep_delay > 30",
    "Show flights in month 2 with dep_delay > 30",
    "Show flights with arr_delay > 30",
])
def test_reject_incomplete_plan(dataset, question):
    plan = AnalysisPlan.model_validate({"plan": {"tool": "filter", "filters": [
        {"column": "dep_delay", "operator": "gt", "value": 30}]}})
    with pytest.raises(SemanticValidationError):
        execute_plan(plan, dataset[0], question)


def test_timezone_and_index(dataset):
    df, profile = dataset
    assert profile["type_distribution"]["identifier"] == 1
    assert df.time_hour.dt.hour.iloc[0] == 10
    assert profile["type_distribution"]["datetime"] == 1


def test_rate_report_and_chart(monkeypatch):
    monkeypatch.setattr(web, "state", web.ApplicationState())
    with web.app.test_client() as client:
        client.environ_base["HTTP_X_DATAAI_REQUEST"] = "1"
        client.post("/api/upload", data={"file": (BytesIO(DATA), "sample.csv")})
        answer = client.post("/api/analyze", json={"question": QUESTION}).json["data"]
        assert answer["visualization"]["data"][0]["x"] == [50, 0]
        assert answer["insights"]["mode"] == "deterministic"
        report = client.get("/api/report/" + answer["analysis_id"])
        assert b"50.0000%" in report.data and b"Eligible" in report.data
