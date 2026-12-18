"""Run with python -m benchmarks.run from the repository root."""
import json
import math
import statistics
import sys
from pathlib import Path

import pandas as pd

from config import OLLAMA_MODEL
from dataai.pipeline import analyze_question, initialize_dataset


def cases(df):
    for metric in ("revenue", "profit", "quantity", "cost", "discount"):
        for word, op in (("total", "sum"), ("average", "mean"), ("maximum", "max"), ("minimum", "min")):
            yield f"What is the {word} {metric}?", getattr(df[metric], op)(), "describe", metric, op
        for region in ("Germany", "France"):
            for word, op in (("total", "sum"), ("average", "mean")):
                value = getattr(df.loc[df.region == region, metric], op)()
                yield f"Show {word} {metric} in {region}", value, "describe", metric, op
        for group in ("region", "product"):
            totals = df.groupby(group)[metric].sum()
            yield (f"Which {group} has the highest total {metric}?",
                   [totals.idxmax(), float(totals.max())], "aggregate", metric, "sum")


def paraphrases(df):
    for question, column, operation, region in (
        ("How much revenue did we generate overall?", "revenue", "sum", None),
        ("What was the mean profit per order?", "profit", "mean", None),
        ("How many units were sold in total? Use quantity.", "quantity", "sum", None),
        ("Find the smallest recorded cost.", "cost", "min", None),
        ("Tell me the largest discount recorded.", "discount", "max", None),
        ("How much revenue came from Germany?", "revenue", "sum", "Germany"),
        ("For France, what was the mean profit?", "profit", "mean", "France"),
        ("Sum the quantity sold in Italy.", "quantity", "sum", "Italy"),
        ("In Spain, how much did the costs add up to?", "cost", "sum", "Spain"),
        ("For Belgium, what was the average discount?", "discount", "mean", "Belgium"),
    ):
        subset = df if region is None else df[df.region == region]
        yield question, getattr(subset[column], operation)(), "describe", column, operation


def main():
    source = Path("examples/sales_data.csv")
    df, profile = initialize_dataset(source.name, source.read_bytes())
    reference = pd.read_csv(source)
    rows = []
    alternate = "--paraphrases" in sys.argv
    suite = paraphrases if alternate else cases
    for question, expected, tool, metric, op in suite(reference):
        answer = analyze_question(question, df, profile)
        a = answer.get("analysis") or {}
        metrics = answer["metrics"]
        result = a.get("result")
        actual = None
        if a.get("tool") == "describe":
            actual = result.get("value")
        elif a.get("tool") == "aggregate" and result:
            actual = [result[0]["group_value"], result[0]["metric_value"]]
        correct = (a.get("tool") == tool and a.get("operation") == op
                   and a.get("column", a.get("metric")) == metric)
        if isinstance(expected, list):
            correct = (correct and isinstance(actual, list) and actual[0] == expected[0]
                       and math.isclose(actual[1], expected[1], abs_tol=0.0001))
        else:
            expected = float(expected)
            correct = correct and actual is not None and math.isclose(actual, expected, abs_tol=0.0001)
        row = dict(question=question, expected=expected, actual=actual, correct=bool(correct),
                   status=answer["status"], ms=metrics["total_time_ms"],
                   tokens=metrics.get("total_tokens", 0), plan=answer.get("plan"))
        rows.append(row)
        print(len(rows), question, correct, row["tokens"], flush=True)
    Path("benchmarks/paraphrases.json" if alternate else "benchmarks/results.json").write_text(json.dumps(
        dict(model=OLLAMA_MODEL, cases=rows), indent=2))
    print(sum(r["correct"] for r in rows), statistics.median(r["ms"] for r in rows))


if __name__ == "__main__":
    main()
