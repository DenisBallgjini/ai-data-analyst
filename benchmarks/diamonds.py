"""Reproduce the seven diamond prompts with independent standard-library checks."""
import csv
import sys
from collections import defaultdict
from io import BytesIO
from math import isclose
from pathlib import Path
from statistics import correlation, mean, median

from app import app


QUESTIONS = (
    'For diamonds with color G and carat at least 1, rank all cuts by average price, highest first.',
    'Among diamonds weighing at least 1 carat, what percentage cost less than $5,000 for each cut?',
    'By cut, what percentage of rows with carat >= 1 have price < 5000?',
    'For Ideal cut diamonds only, what is the Pearson correlation between carat and price?',
    'How many diamonds have at least one zero dimension (x = 0 OR y = 0 OR z = 0)? Count each diamond only once.',
    'Rank the top 3 clarity grades by median price where cut = Ideal and carat >= 1.',
    'Show mean price by cut where color = G and carat >= 1, sorted descending.',
)


def groups(rows, key):
    prices = defaultdict(list)
    for row in rows:
        prices[row[key]].append(int(row["price"]))
    return prices


def ranking(result, prices, operation, limit=None):
    labels = sorted(prices, key=lambda k: operation(prices[k]), reverse=True)[:limit]
    return [r["group_value"] for r in result] == labels and all(
        r["valid_count"] == len(prices[key])
        and isclose(r["metric_value"], operation(prices[key]), abs_tol=0.000051)
        for key, r in zip(labels, result))


def check(source):
    raw = Path(source).read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    assert len(rows) == 53940
    eligible = [r for r in rows if float(r["carat"]) >= 1]
    by_cut = groups(eligible, "cut")
    g = groups([r for r in eligible if r["color"] == "G"], "cut")
    ideal = [r for r in rows if r["cut"] == "Ideal"]
    clarity = groups([r for r in ideal if float(r["carat"]) >= 1], "clarity")
    expected = correlation([float(r["carat"]) for r in ideal], [int(r["price"]) for r in ideal])
    zeros = sum(any(float(r[k]) == 0 for k in ("x", "y", "z")) for r in rows)

    client = app.test_client()
    client.environ_base["HTTP_X_DATAAI_REQUEST"] = "1"
    assert client.post("/api/upload", data={"file": (BytesIO(raw), "diamonds.csv")}).status_code == 200
    for i, question in enumerate(QUESTIONS, 1):
        answer = client.post("/api/analyze", json={"question": question}).json["data"]
        assert answer["status"] == "success", (i, answer["message"])
        analysis = answer["analysis"]
        result = analysis["result"]
        if i in (1, 7):
            assert ranking(result, g, mean)
        elif i in (2, 3):
            assert {r["group_value"] for r in result} == set(by_cut)
            for record in result:
                values = by_cut[record["group_value"]]
                n = sum(v < 5000 for v in values)
                assert (record["matched"], record["eligible"]) == (n, len(values))
                assert isclose(record["percentage"], 100 * n / len(values), abs_tol=1e-6)
        elif i == 4:
            assert isclose(result["coefficient"], expected, abs_tol=1e-6)
            assert analysis["metadata"]["valid_pairs"] == len(ideal)
        elif i == 5:
            assert result["value"] == zeros
        elif i == 6:
            assert ranking(result, clarity, median, 3)
        if i != 5:
            assert answer["visualization"]
        assert client.get("/api/report/" + answer["analysis_id"]).status_code == 200
        print("PASS", i, answer["tool"], answer["metrics"]["inference_attempts"], question)


if __name__ == "__main__":
    check(sys.argv[1])
