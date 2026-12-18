"""Run once per commit. Keep original results, including errors and abstentions."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from config import OLLAMA_MODEL
from dataai.pipeline import analyze_question, initialize_dataset
import pandas as pd


def normalized(analysis):
    raw = analysis["result"]
    if isinstance(raw, dict):
        return raw.get("value", raw.get("coefficient"))
    if not raw or any("group_value" not in row for row in raw):
        return None
    return [
        [str(row["group_value"]), row.get("metric_value", row.get("percentage"))] for row in raw
    ]


def same(a, b):
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return math.isclose(a, b, abs_tol=0.000051, rel_tol=1e-8)


def compare(expected, actual):
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            return False
        reference = dict(expected)
        return set(reference) == {g for g, v in actual} and all(
            same(v, reference[g]) and same(v, expected[i][1]) for i, (g, v) in enumerate(actual)
        )
    return same(expected, actual)


def run(directory, dest, suite):
    datasets = {}
    summary = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        model=OLLAMA_MODEL,
        inputs={},
        cases=[],
    )
    with dest.open("x") as out:
        for name, question, reference in suite():
            if name not in datasets:
                path = directory / (name + ".csv")
                raw = path.read_bytes()
                summary["inputs"][name] = hashlib.sha256(raw).hexdigest()
                datasets[name] = (*initialize_dataset(path.name, raw), pd.read_csv(path))
            df, profile, source = datasets[name]
            case = dict(dataset=name, question=question)
            try:
                result = analyze_question(question, df, profile)
                case.update(
                    status=result["status"],
                    message=result["message"],
                    plan=result["plan"],
                    ms=result["metrics"]["total_time_ms"],
                    attempts=result["metrics"]["inference_attempts"],
                )
                if result["status"] == "success":
                    case["actual"] = normalized(result["analysis"])
                    case["verification"] = result["analysis"].get("verification")
            except Exception as exc:
                case.update(status="error", message=str(exc)[:240])
            expected = reference(source)
            if isinstance(expected, pd.Series):
                expected = [[str(k), float(v)] for k, v in expected.items()]
            else:
                expected = float(expected)
            case["expected"] = expected
            case["correct"] = compare(expected, case.get("actual"))
            summary["cases"].append(case)
            print(name, case["correct"], case["status"], question, flush=True)
            out.seek(0)
            json.dump(summary, out, indent=2, allow_nan=False)
            out.truncate()
            out.flush()


if __name__ == "__main__":
    from benchmarks.holdout import cases

    run(Path(sys.argv[1]), Path(sys.argv[2]), cases)
