"""Cross-domain composition and injected errors. No external model needed."""

from io import BytesIO

import pandas as pd
import pytest

import app as web
from dataai.pipeline import initialize_dataset, analyze_question, execute_plan
from dataai.relational import Query, QueryEngine, QueryPlan, execute_query
from dataai.validation import SemanticValidationError

DATA = (
    b"division,year,paid,owed,qty\n"
    b"North,2017,15,5,0\nNorth,2018,5,10,5\nNorth,2018,12,4,3\n"
    b"South,2017,20,10,3\nSouth,2018,32,12,2\nWest,2017,80,1,1\n"
)


@pytest.fixture
def dataset(monkeypatch):
    def no_guess(**kwargs):
        pytest.fail("Explicit step was lost before execution")

    monkeypatch.setattr("dataai.planner.generate_structured", no_guess)
    return initialize_dataset("accounts.csv", DATA)


def run(q, dataset):
    a = analyze_question(q, *dataset)
    assert a["status"] == "success", a["message"]
    assert a["analysis"]["verification"] == "DuckDB + Pandas"
    return a["analysis"]["result"]


def test_minimum_and_arithmetic(dataset):
    rows = run(
        "Which division has the largest average gap between paid and owed? "
        "Only include divisions with at least 2 records.",
        dataset,
    )
    assert rows == [dict(group_value="South", valid_count=2, metric_value=15)]


def test_row_ratios_not_ratio_of_sums(dataset):
    rows = run("Rank divisions by average paid divided by qty, highest first.", dataset)
    north = next(r for r in rows if r["group_value"] == "North")
    assert north["metric_value"] == 2.5 and north["valid_count"] == 2


def test_periods_and_signed_change(dataset):
    rows = run("For each division how much did average paid change from 2017 to 2018?", dataset)
    assert [(r["group_value"], r["metric_value"]) for r in rows] == [("South", 12), ("North", -6.5)]
    rev = run("For each division how did average paid change from 2018 to 2017?", dataset)
    assert [r["metric_value"] for r in rev] == [6.5, -12]


def test_calendar_and_percent():
    df, p = initialize_dataset("x.csv", b"day,paid\n2012-01-01,10\n2013-01-01,16\n")
    assert (
        run("What was the percentage change in average paid from 2012 to 2013?", (df, p))[0][
            "metric_value"
        ]
        == 60
    )


def test_mixed_expression(dataset):
    result = run("Count rows where (paid >= 20 OR owed = 5) AND qty > 1", dataset)
    assert result == {"value": 2}


def test_mixed_filters_and_derived_measure(dataset):
    rows = run("Rank divisions by average paid minus owed where year = 2018 and qty >= 2", dataset)
    assert [r["metric_value"] for r in rows] == [20, 1.5]


def test_crosscheck_disagreement_stops_publication(monkeypatch, dataset):
    original = QueryEngine.run

    def corrupt(engine, plan):
        table = original(engine, plan)
        table.loc[table.index[-1], "score"] += 1
        return table

    monkeypatch.setattr(QueryEngine, "run", corrupt)
    answer = analyze_question("Rank the top 1 division by average paid minus owed", *dataset)
    assert answer["status"] == "clarification" and answer["analysis"] is None
    assert "disagreed" in answer["message"]


def test_witness_rejects_lost_step(dataset):
    bad = QueryPlan(plan=Query(operation="mean", metric="paid", group_by="division"))
    with pytest.raises(SemanticValidationError):
        execute_plan(bad, dataset[0], "Rank divisions by average paid minus owed")


def test_limited_or_logic_and_nulls():
    df = pd.DataFrame({"start": [0, 1, 2, 3, None], "end": [2, 1, 1, 1, 1]})
    for op, expected in (("add", 2.75), ("multiply", 1.5), ("subtract", 0.25), ("divide", 1.5)):
        plan = Query(operation="mean", metric="start", math_op=op, operand="end")
        assert execute_query(df, plan)["result"]["value"] == expected


def test_unknown_conditions_do_not_disappear(dataset):
    answer = analyze_question(
        "Rank divisions by average paid minus owed where ghost >= 50", *dataset
    )
    assert answer["status"] == "clarification"


def test_html_and_chart(monkeypatch):
    monkeypatch.setattr(web, "state", web.ApplicationState())
    with web.app.test_client() as c:
        c.environ_base["HTTP_X_DATAAI_REQUEST"] = "1"
        c.post("/api/upload", data={"file": (BytesIO(DATA), "accounts.csv")})
        a = c.post(
            "/api/analyze", json={"question": "Rank divisions by mean paid minus owed"}
        ).json["data"]
        assert a["visualization"]["data"][0]["x"][0] == 79
        report = c.get("/api/report/" + a["analysis_id"])
        assert b"DuckDB + Pandas" in report.data and b"Per row" in report.data
