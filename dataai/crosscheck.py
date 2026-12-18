"""Cross-check supported single-tool answers using the original uploaded rows."""

import math

import pandas as pd

from dataai.conditional import Clarify
from dataai.relational import Predicate, Query, QueryEngine, independent


def require(condition):
    if not condition:
        raise Clarify("The independent result check failed. No figures were published.")


def close(x, y, precision=4):
    return math.isclose(x, y, rel_tol=1e-12, abs_tol=0.51 * 10 ** (-precision))


def check_answer(df, result):
    tool = result["tool"]
    if tool not in {"aggregate", "correlation", "describe", "count_rows", "rate"}:
        return
    if tool == "rate":

        def condition(key):
            rule = result[key]
            return Predicate(column=rule["column"], op=rule["operator"], value=rule["value"])

        eligible, target = condition("eligible"), condition("outcome")
        # A count of non-null outcomes in the cohort is the denominator.
        with QueryEngine(df) as engine:
            group = engine._quote_column(result["group_by"])
            left, right = [engine._quote_column(c.column) for c in (eligible, target)]
            op = {"eq": "=", "gt": ">", "gte": ">=", "lte": "<=", "lt": "<"}
            sql = f"""SELECT CAST({group} AS VARCHAR) AS label, count(*) AS n,
                      count(*) FILTER (WHERE {right} {op[target.op]} ?) AS hits
                      FROM dataset WHERE {group} IS NOT NULL AND isfinite({left})
                      AND isfinite({right}) AND {left} {op[eligible.op]} ? GROUP BY {group}"""
            counts = {
                r.label: (r.n, r.hits)
                for r in engine._execute(sql, [target.value, eligible.value]).itertuples()
            }
        require(len(counts) == len(result["result"]))
        for row in result["result"]:
            n, hits = row["eligible"], row["matched"]
            require(
                counts.get(row["group_value"]) == (n, hits)
                and n > 0
                and close(row["percentage"], 100 * hits / n, 6)
            )
    elif tool == "count_rows":
        terms = [
            Predicate(column=c["column"], op=c["operator"], value=c["value"])
            for c in result["conditions"]
        ]
        branches = [terms] if result["logic"] == "and" else [[term] for term in terms]
        _, matches, _ = independent(df, Query(operation="count", any_of=branches))
        require(matches == result["result"]["value"])
    else:
        filters = result.get("filters") or []
        if any(
            f["operator"] == "contains"
            or isinstance(f["value"], bool)
            or pd.api.types.is_datetime64_any_dtype(df[f["column"]])
            for f in filters
        ):
            return
        terms = [Predicate(column=f["column"], op=f["operator"], value=f["value"]) for f in filters]
        operation = result.get("operation", tool)
        if operation not in {"mean", "sum", "min", "max", "median", "correlation"}:
            return
        query = Query(
            operation=operation,
            metric=result.get("metric", result.get("column", result.get("column_x"))),
            operand=result.get("column_y"),
            group_by=result.get("group_by"),
            any_of=[terms] if terms else [],
        )
        if tool == "aggregate":
            if pd.api.types.is_datetime64_any_dtype(df[query.group_by]):
                return
            expected, _, _ = independent(df, query)
            returned = result["result"]
            require(len(returned) == min(result["limit"], result["metadata"]["total_groups"]))
            direction = 1 if result["sort"] == "ascending" else -1
            ordered = sorted((r["score"] for r in expected.values()), reverse=direction < 0)
            for i, row in enumerate(returned):
                if row["metric_value"] is None:
                    require(i >= len(ordered))
                    continue
                key = str(row["group_value"])
                if key not in expected and isinstance(row["group_value"], int):
                    key = str(float(row["group_value"]))
                require(
                    key in expected
                    and expected[key]["n"] == row["valid_count"]
                    and close(expected[key]["score"], row["metric_value"])
                    and close(ordered[i], row["metric_value"])
                )
        else:
            with QueryEngine(df) as engine:
                reference = engine.run(query)
            require(len(reference) == 1)
            row = reference.iloc[0]
            key, size, precision = (
                ("coefficient", "valid_pairs", 6)
                if tool == "correlation"
                else ("value", "valid_count", 4)
            )
            require(
                close(row["score"], result["result"][key], precision)
                and row["n"] == result["metadata"][size]
            )
    result["verification"] = "DuckDB + Pandas"
