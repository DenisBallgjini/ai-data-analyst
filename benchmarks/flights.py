"""Test Flask and local Ollama against Q1 2013 nycflights13, with independent CSV references."""
import csv
import sys
from collections import defaultdict
from io import BytesIO
from math import isclose
from pathlib import Path
from statistics import mean

from app import app


def check(path):
    data = Path(path).read_bytes()
    rows = list(csv.DictReader(data.decode("utf-8-sig").splitlines()))
    assert len(rows) == 80789 and {r["month"] for r in rows} == {"1", "2", "3"}
    client = app.test_client()
    client.environ_base["HTTP_X_DATAAI_REQUEST"] = "1"
    upload = client.post("/api/upload", data={"file": (BytesIO(data), "flights.csv")})
    assert upload.status_code == 200, upload.json
    failures = []

    def ask(question, verify):
        answer = client.post("/api/analyze", json={"question": question}).json["data"]
        try:
            assert answer["status"] == "success", answer["message"]
            analysis = answer["analysis"]
            assert verify(analysis), str(analysis["result"])[:350]
            assert answer["insights"]
            if analysis["tool"] != "describe":
                assert answer["visualization"]
            report = client.get("/api/report/" + answer["analysis_id"])
            assert report.status_code == 200
            print("PASS", question, answer["metrics"]["inference_attempts"], flush=True)
        except (AssertionError, KeyError, TypeError, IndexError) as error:
            failures.append(question)
            print("FAIL", question, error, flush=True)

    def means(records, key, metric):
        values = defaultdict(list)
        for row in records:
            if row[metric]:
                values[row[key]].append(float(row[metric]))
        return {key: mean(group) for key, group in values.items()}

    def ranking(values, limit=None):
        expected = sorted(values, key=values.get, reverse=True)[:limit]
        return lambda a: [r["group_value"] for r in a["result"]] == expected and all(
            isclose(r["metric_value"], values[r["group_value"]], abs_tol=0.000051)
            for r in a["result"])

    feb = [r for r in rows if r["origin"] == "JFK" and r["month"] == "2"]
    expected = mean(float(r["arr_delay"]) for r in feb if r["arr_delay"])
    ask("For flights from JFK in February (month 2), what was the average arrival delay?",
        lambda a: isclose(a["result"]["value"], expected, abs_tol=0.000051))
    ask("For flights from JFK in month 2, rank the top 3 carriers by highest average arrival delay.",
        ranking(means(feb, "carrier", "arr_delay"), 3))

    def rates(group, cutoff, inclusive, threshold):
        counts = defaultdict(lambda: [0, 0])
        for r in rows:
            if not r["dep_delay"] or not r["arr_delay"]:
                continue
            delay = float(r["dep_delay"])
            if delay > cutoff or (inclusive and delay == cutoff):
                counts[r[group]][0] += float(r["arr_delay"]) <= threshold
                counts[r[group]][1] += 1
        return lambda a: len(counts) == len(a["result"]) and all(
            [r["matched"], r["eligible"]] == counts[r["group_value"]]
            and isclose(r["percentage"], 100 * r["matched"] / r["eligible"], abs_tol=1e-6)
            for r in a["result"])

    ask("For each origin airport, what percentage of flights that departed at least 30 minutes late "
        "arrived on time or early (arr_delay <= 0)? Exclude missing arrival delays.",
        rates("origin", 30, True, 0))
    ewr = means([r for r in rows if r["origin"] == "EWR"], "month", "dep_delay")
    ask("Compare January (month 1) with March (month 3) for flights from EWR. "
        "How many minutes did average departure delay change between those months?",
        lambda a: isclose(a["summary"]["change"], ewr["3"] - ewr["1"], abs_tol=1e-6))
    ask("Show average dep_delay by month for flights where origin is EWR, sorted by highest average first.",
        lambda a: [r["month"] for r in a["result"]] == ["March", "January", "February"]
        and all(isclose(r["mean"], ewr[m], abs_tol=1e-6) for r, m in zip(a["result"], "312")))
    march = [r for r in rows if r["month"] == "3" and float(r["distance"]) > 1000]
    ask("For flights in month 3 with distance greater than 1000 miles, compare the average arrival "
        "delay by origin airport, highest first.", ranking(means(march, "origin", "arr_delay")))
    ask("By carrier, what percentage of flights with dep_delay > 45 have arr_delay <= 5?",
        rates("carrier", 45, False, 5))
    jfk = means([r for r in rows if r["origin"] == "JFK"], "month", "arr_delay")
    ask("Compare March and January average arrival delay for origin JFK.",
        lambda a: isclose(a["summary"]["change"], jfk["1"] - jfk["3"], abs_tol=1e-6))
    if failures:
        raise SystemExit(f"{len(failures)} questions failed")


if __name__ == "__main__":
    check(sys.argv[1])
