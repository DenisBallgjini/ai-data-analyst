"""Model-only trial. No local grammar, no retries, no access to answers."""

import json
from pathlib import Path
from statistics import median

from config import OLLAMA_MODEL
from dataai.llm import generate_structured, LLMError
from dataai.planner import build_dynamic_schema, build_user_prompt, SYSTEM_PROMPT
from dataai.intent import inspect_intent
from dataai.schemas import parse_analysis_plan

META = {
    "branch": "categorical",
    "team": "categorical",
    "period": "numeric",
    "units": "numeric",
    "income": "numeric",
    "expenses": "numeric",
    "rating": "numeric",
}
CASES = [
    ("How much money came in altogether?", "describe", "income", "sum", None, None),
    ("Give me the median rating.", "describe", "rating", "median", None, None),
    ("How many units were sold in total? Use units.", "describe", "units", "sum", None, None),
    (
        "Which team reported the lowest average expenses?",
        "aggregate",
        "expenses",
        "mean",
        "team",
        "ascending",
    ),
    (
        "List the three branches with the highest total income.",
        "aggregate",
        "income",
        "sum",
        "branch",
        "descending",
    ),
    ("Compare mean rating across teams.", "aggregate", "rating", "mean", "team", None),
    ("For the East branch, how much income did we make?", "describe", "income", "sum", None, None),
    (
        "How closely do expenses and income move together?",
        "correlation",
        "expenses",
        None,
        "income",
        None,
    ),
    (
        "What's the maximum number of units in a single observation?",
        "describe",
        "units",
        "max",
        None,
        None,
    ),
    (
        "Rank teams by total units from smallest to largest.",
        "aggregate",
        "units",
        "sum",
        "team",
        "ascending",
    ),
]


def trial():
    results = []
    for q, tool, metric, operation, other, order in CASES:
        intent = inspect_intent(q, META)
        row = dict(question=q, correct=False)
        try:
            answer = generate_structured(
                SYSTEM_PROMPT,
                build_user_prompt(q, META, intent),
                build_dynamic_schema(META, intent),
            )
            row.update(ms=answer.inference_time_ms, tokens=answer.total_tokens)
            plan = parse_analysis_plan(answer.content)
            row["plan"] = plan.plan.model_dump()
            args = plan.get_arguments() if plan.is_executable else {}
            correct = tool == plan.tool_name
            if tool == "correlation":
                correct &= {args.get("column_x"), args.get("column_y")} == {metric, other}
            else:
                correct &= (
                    args.get("column", args.get("metric")) == metric
                    and args.get("operation") == operation
                )
                correct &= args.get("group_by") == other and (
                    order is None or order == args.get("sort")
                )
            if "lowest average" in q:
                correct &= args.get("limit") == 1
            if "three branches" in q:
                correct &= args.get("limit") == 3
            expected = (
                [{"column": "branch", "operator": "eq", "value": "East"}] if "East" in q else []
            )
            row["correct"] = correct and args.get("filters", []) == expected
        except (LLMError, ValueError) as exc:
            row["error"] = type(exc).__name__
        results.append(row)
        print(OLLAMA_MODEL, q, row["correct"], flush=True)
    times = [r["ms"] for r in results if "ms" in r]
    result = dict(
        model=OLLAMA_MODEL,
        correct=sum(r["correct"] for r in results),
        median_ms=median(times) if times else None,
        cases=results,
    )
    Path("benchmarks", OLLAMA_MODEL.replace(":", "-").replace("/", "-") + ".json").write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    trial()
