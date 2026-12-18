"""Cross-domain checks for request preservation and unsupported scopes."""
import pytest

from dataai.pipeline import initialize_dataset, analyze_question, execute_plan
from dataai.schemas import AnalysisPlan
from dataai.validation import SemanticValidationError


@pytest.fixture
def readings(monkeypatch):
    def offline(**kwargs):
        pytest.fail("The explicit schema should resolve this question without inference")
    monkeypatch.setattr("dataai.planner.generate_structured", offline)
    return initialize_dataset("sensors.csv", (
        b"Station,Mode,Load,Temperature,Air Speed,Humidity\n"
        b"North,Day,1,1,5,0\nNorth,Day,2,2,6,0\n"
        b"South,Day,3,3,8,2\nSouth,Day,4,4,7,3\n"
        b"North,Night,1,12,0,0\nSouth,Night,2,9,0,5\n"
        b"North,Night,3,6,0,1\nNorth,Night,4,3,4,9\n"
    ))


@pytest.mark.parametrize("question,expected", [
    ("Rank all stations by average temperature where mode = Day and load >= 2.", [3.5, 2]),
    ("Show median air speed by station where mode = Day and load >= 1, sorted ascending.", [5.5, 7.5]),
    ("Rank the top 1 station by median temperature where mode = Day and load >= 1.", [3.5]),
    ("Show sum of load by station where mode = Night, sorted descending.", [8, 2]),
])
def test_sensor_groups(readings, question, expected):
    answer = analyze_question(question, *readings)
    assert answer["status"] == "success"
    assert [r["metric_value"] for r in answer["analysis"]["result"]] == expected


def test_correlation_only_uses_requested_records(readings):
    answer = analyze_question("For Night mode only, what is the correlation between load and temperature?", *readings)
    result = answer["analysis"]
    assert result["metadata"]["valid_pairs"] == 4
    assert result["metadata"]["source_rows"] == 8
    assert result["result"]["coefficient"] == -1


@pytest.mark.parametrize("logic,count", [("OR", 5), ("AND", 1)])
def test_overlapping_conditions(readings, logic, count):
    answer = analyze_question(f"Count rows where humidity = 0 {logic} air_speed = 0", *readings)
    assert answer["analysis"]["result"]["value"] == count


def test_conditional_percentage_on_new_columns(readings):
    answer = analyze_question("Among readings with load at least 2, what percentage have "
                              "temperature below 5 for each station?", *readings)
    assert [(r["matched"], r["eligible"]) for r in answer["analysis"]["result"]] == [(2, 3), (2, 3)]


@pytest.mark.parametrize("question,proposal", [
    ("Show mean load by station", dict(tool="describe", column="load", operation="mean")),
    ("For Day mode only, what is the correlation between load and humidity?",
     dict(tool="correlation", column_x="load", column_y="humidity")),
    ("Rank the top 2 stations by median temperature",
     dict(tool="aggregate", metric="temperature", operation="mean", group_by="station", limit=2)),
    ("Show average temperature by station where load >= 1",
     dict(tool="aggregate", metric="temperature", operation="mean", group_by="station")),
    ("Rank the bottom 2 stations by mean load",
     dict(tool="aggregate", metric="load", operation="mean", group_by="station", sort="descending", limit=2)),
])
def test_incomplete_execution_is_blocked(readings, question, proposal):
    with pytest.raises(SemanticValidationError):
        execute_plan(AnalysisPlan(plan=proposal), readings[0], question)


@pytest.mark.parametrize("question", [
    "Count rows where load > 0 OR temperature < 10 AND humidity = 0",
    "Count rows where load > 0 OR unknown = 0",
    "Show median temperature by station where mode = Holiday",
    "Show average temperature by station excluding Night mode",
])
def test_unsupported_requirements_clarify(readings, question):
    assert analyze_question(question, *readings)["status"] == "clarification"


def test_leading_category_value_and_ambiguous_value(readings):
    answer = analyze_question("For Night, what was the mean temperature?", *readings)
    assert answer["analysis"]["result"]["value"] == 7.5
    duplicate = initialize_dataset("places.csv", b"town,county,sales\nEast,East,50\nWest,East,80\n")
    assert analyze_question("For East, show total sales", *duplicate)["status"] == "clarification"


def test_anomaly_scope(readings):
    plan = AnalysisPlan(plan={"tool": "anomaly", "column": "temperature",
                              "filters": [{"column": "mode", "operator": "eq", "value": "Night"}]})
    df, _ = readings
    import pandas as pd
    result = execute_plan(plan, pd.concat([df] * 10, ignore_index=True),
                          "Check temperature outliers for Night mode only")
    assert result["metadata"]["matched_rows"] == 40


def test_multiword_category():
    assets = initialize_dataset("inventory.csv", b"kind,area,units\nNew York,East,13\nNew,East,20\nNew York,West,9\n")
    answer = analyze_question("Rank areas by total units where kind = New York.", *assets)
    assert [r["metric_value"] for r in answer["analysis"]["result"]] == [13, 9]
