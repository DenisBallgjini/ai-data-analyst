"""Bounded relational operations, evaluated separately by DuckDB and Pandas.

The public plan contains typed column references and literals only. There is
no text-to-SQL route. The two evaluators share a plan, not intermediate data.
"""

import math
import operator
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import Field, model_validator

from config import MAX_RESULT_ROWS
from dataai.conditional import Clarify
from dataai.schemas import AnalysisPlan, ColumnName, ResultLimit, StrictSchema
from dataai.sql_engine import DataEngine


class Predicate(StrictSchema):
    column: ColumnName
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte"]
    value: int | float | str


class Periods(StrictSchema):
    column: ColumnName
    start: int
    end: int
    percent: bool = False


class Query(StrictSchema):
    tool: Literal["query"] = "query"
    # Disjunction of conjunctions, with an explicit size limit.
    any_of: list[list[Predicate]] = Field(default_factory=list, max_length=12)
    metric: ColumnName | None = None
    math_op: Literal["subtract", "divide", "multiply", "add"] | None = None
    operand: ColumnName | None = None
    operation: Literal["count", "mean", "median", "sum", "min", "max", "correlation"]
    group_by: ColumnName | None = None
    minimum_rows: int = Field(default=1, ge=1, le=100000)
    compare: Periods | None = None
    ascending: bool = False
    limit: ResultLimit = MAX_RESULT_ROWS

    @model_validator(mode="after")
    def consistent(self):
        if any(not branch for branch in self.any_of) or sum(map(len, self.any_of)) > 24:
            raise ValueError("Too many conditions or an empty branch.")
        if (self.operation == "count") != (self.metric is None):
            raise ValueError("Use row count or a numeric measure.")
        if bool(self.operand) != bool(self.math_op or self.operation == "correlation"):
            raise ValueError("A binary operation requires two columns.")
        if self.operation in ("correlation", "count") and self.math_op:
            raise ValueError("Choose one calculation.")
        if self.group_by is None and (self.minimum_rows > 1 or self.limit != MAX_RESULT_ROWS):
            raise ValueError("A group constraint requires a grouping column.")
        if self.compare and (self.compare.start == self.compare.end or self.minimum_rows > 1):
            raise ValueError("Choose distinct periods without minimum group size.")
        return self

    def check_fields(self, metadata):
        for name in (self.metric, self.operand):
            if name and metadata.get(name) != "numeric":
                raise Clarify(f"Select a numeric field instead of {name}.")
        if self.group_by and self.group_by not in metadata:
            raise Clarify("Choose an existing group column.")
        if self.compare and metadata.get(self.compare.column) not in {"numeric", "datetime"}:
            raise Clarify("Select a year or date column.")
        for branch in self.any_of:
            for term in branch:
                kind = metadata.get(term.column)
                if isinstance(term.value, str):
                    if kind not in {"text", "identifier", "categorical"} or term.op not in (
                        "eq",
                        "ne",
                    ):
                        raise Clarify("Use equality for category filters.")
                elif kind != "numeric":
                    raise Clarify("The requested numerical filter needs a numeric column.")


class QueryPlan(AnalysisPlan):
    plan: Query


class QueryEngine(DataEngine):
    def run(self, plan):
        col = self._quote_column
        params = []
        branches = []
        for branch in plan.any_of:
            tests = []
            for term in branch:
                left = col(term.column)
                op = {"eq": "=", "ne": "<>", "lt": "<", "gt": ">", "lte": "<=", "gte": ">="}[
                    term.op
                ]
                if isinstance(term.value, str):
                    left = f"LOWER(CAST({left} AS VARCHAR))"
                    params.append(term.value.lower())
                else:
                    params.append(term.value)
                tests.append(f"{left} {op} ?")
            branches.append("(" + " AND ".join(tests) + ")")
        where = " OR ".join(branches) or "TRUE"
        group = f"CAST({col(plan.group_by)} AS VARCHAR)" if plan.group_by else "'All'"
        measure = f"CAST({col(plan.metric)} AS DOUBLE)" if plan.metric else "1"
        second = f"CAST({col(plan.operand)} AS DOUBLE)" if plan.operand else "1"
        if plan.math_op:
            op = {"divide": "/", "subtract": "-", "multiply": "*", "add": "+"}[plan.math_op]
            right = f"NULLIF({second}, 0)" if plan.math_op == "divide" else second
            measure = f"({measure} {op} {right})"
        aggregate = {
            "mean": "AVG(v)",
            "sum": "SUM(v)",
            "median": "MEDIAN(v)",
            "count": "COUNT(*)",
            "min": "MIN(v)",
            "max": "MAX(v)",
            "correlation": "CORR(v, w)",
        }[plan.operation]
        period = "0"
        if plan.compare:
            period = col(plan.compare.column)
            if pd.api.types.is_datetime64_any_dtype(self._frame[plan.compare.column]):
                period = f"YEAR({period})"
            where = f"({where}) AND {period} IN (?, ?)"
            params.extend([plan.compare.start, plan.compare.end])
        base = f"""
            WITH selected AS (
                SELECT {group} AS g, {measure} AS v, {second} AS w, {period} AS p
                FROM dataset WHERE {where}
            ), grouped AS (
                SELECT g,p,{aggregate} AS result,COUNT(*) AS n FROM selected
                WHERE g IS NOT NULL AND isfinite(v) AND isfinite(w)
                GROUP BY g,p HAVING COUNT(*) >= ?
            )
        """
        params.append(plan.minimum_rows)
        if plan.compare:
            delta = "(b.result - a.result)"
            if plan.compare.percent:
                delta = f"100 * {delta} / NULLIF(a.result, 0)"
            query = f"""SELECT a.g, a.result AS before_value, b.result AS after_value,
                        a.n AS before_count, b.n AS after_count, {delta} AS score
                        FROM grouped a JOIN grouped b USING(g) WHERE a.p=? AND b.p=?"""
            params.extend([plan.compare.start, plan.compare.end])
        else:
            query = "SELECT g, result AS score, n FROM grouped"
        # Compare *all* eligible groups before ranking, including boundary ties.
        return self._execute(base + query, params)

    def __init__(self, df):
        super().__init__(df)
        self._frame = df


def independent(df, plan):
    """Recompute from original rows without calling the SQL executor."""
    include = pd.Series(not plan.any_of, index=df.index)
    for branch in plan.any_of:
        keep = pd.Series(True, index=df.index)
        for test in branch:
            s = df[test.column]
            value = test.value
            if isinstance(value, str):
                s = s.astype("string").str.lower()
                value = value.lower()
            fn = {
                "gt": operator.gt,
                "gte": operator.ge,
                "lt": operator.lt,
                "lte": operator.le,
                "eq": operator.eq,
                "ne": operator.ne,
            }[test.op]
            keep &= s.notna() & fn(s, value).fillna(False)
        include |= keep
    selected = df.loc[include]
    work = pd.DataFrame(index=selected.index)
    work["g"] = selected[plan.group_by].astype("string") if plan.group_by else "All"
    work["v"] = selected[plan.metric].astype(float) if plan.metric else 1.0
    if plan.operand:
        rhs = selected[plan.operand].astype(float)
        if plan.operation == "correlation":
            work["w"] = rhs
        elif plan.math_op == "divide":
            work["v"] = work.v / rhs.replace(0, np.nan)
        else:
            work["v"] = {"subtract": operator.sub, "add": operator.add, "multiply": operator.mul}[
                plan.math_op
            ](work.v, rhs)
    if plan.compare:
        axis = selected[plan.compare.column]
        work["period"] = axis.dt.year if pd.api.types.is_datetime64_any_dtype(axis) else axis
        work = work[work.period.isin([plan.compare.start, plan.compare.end])]
    n = len(work)
    work = work.replace([np.inf, -np.inf], np.nan).dropna()
    keys = ["g", "period"] if plan.compare else "g"
    grouped = work.groupby(keys)
    sizes = grouped.size()
    if plan.operation == "count":
        values = sizes
    elif plan.operation == "correlation":
        if len(sizes) > 500:
            raise Clarify("Use a smaller number of groups for correlation.")
        values = pd.Series(
            {
                k: part.v.corr(part.w)
                if len(part) >= 2 and part.v.nunique() > 1 and part.w.nunique() > 1
                else np.nan
                for k, part in grouped
            },
            dtype=float,
        )
    else:
        values = grouped.v.agg(plan.operation)
    expected = {}
    if plan.compare:
        for name in work.g.unique():
            a, b = (name, plan.compare.start), (name, plan.compare.end)
            if a in sizes and b in sizes:
                start, end = float(values[a]), float(values[b])
                score = end - start
                if plan.compare.percent:
                    score = 100 * score / start if start else np.nan
                expected[name] = dict(
                    before_value=start,
                    after_value=end,
                    before_count=int(sizes[a]),
                    after_count=int(sizes[b]),
                    score=score,
                )
    else:
        expected = {
            name: dict(score=float(values[name]), n=int(count))
            for name, count in sizes.items()
            if count >= plan.minimum_rows
        }
    return expected, n, len(work)


def verify(table, expected):
    mismatch = "Independent numerical checks disagreed. No result was published."
    if len(table) != len(expected) or not table.g.is_unique:
        raise Clarify(mismatch)
    for record in table.to_dict("records"):
        if record["g"] not in expected:
            raise Clarify(mismatch)
        for key, value in expected[record["g"]].items():
            actual = record[key]
            if pd.isna(value) and pd.isna(actual):
                continue
            if not math.isclose(actual, value, rel_tol=1e-9, abs_tol=1e-8):
                raise Clarify(mismatch)


def execute_query(df, plan):
    expected, selected, usable = independent(df, plan)
    with QueryEngine(df) as engine:
        table = engine.run(plan)
    verify(table, expected)
    if plan.operation == "count" and not plan.group_by and not plan.compare and not expected:
        expected["All"] = {"score": 0, "n": 0}
    candidates = [(name, r) for name, r in expected.items() if math.isfinite(r["score"])]
    if not candidates:
        raise Clarify(
            "No usable groups matched. Check the filters, periods and minimum group size."
        )
    candidates.sort(key=lambda pair: ((1 if plan.ascending else -1) * pair[1]["score"], pair[0]))
    rows = []
    for name, r in candidates[: plan.limit]:
        row = {"group_value": name} if plan.group_by else {}
        for key, value in r.items():
            label = {"score": "metric_value", "n": "valid_count"}.get(key, key)
            row[label] = round(value, 8) if isinstance(value, float) else value
        rows.append(row)
    warnings = []
    if selected != usable:
        warnings.append(
            f"Excluded {selected - usable:,} incomplete or non-finite rows, including undefined ratios."
        )
    if plan.compare:
        warnings.append("Only groups with usable values in both requested periods are compared.")
    if len(expected) != len(candidates):
        warnings.append("Undefined values were omitted from the ranking.")
    if len(rows) < len(candidates):
        warnings.append(
            f"Showing {len(rows)} of {len(candidates)} eligible groups. Ties use label order."
        )
    symbol = {"add": "+", "subtract": "−", "multiply": "×", "divide": "/", None: ""}
    metric = plan.metric or "rows"
    if plan.operand:
        metric += f" {symbol[plan.math_op] or 'and'} {plan.operand}"
    description = f"{plan.operation} of {metric}"
    if plan.compare:
        description += f", {plan.compare.start} to {plan.compare.end} " + (
            "percent change" if plan.compare.percent else "change"
        )
    facts = [
        f"{r.get('group_value', 'All')}: {description} = {r['metric_value']:,}." for r in rows[:3]
    ]
    symbols = {"gt": ">", "gte": "≥", "lt": "<", "lte": "≤", "eq": "=", "ne": "≠"}
    steps = []
    if plan.any_of:
        steps.append(
            " OR ".join(
                "(" + " AND ".join(f"{c.column} {symbols[c.op]} {c.value}" for c in branch) + ")"
                for branch in plan.any_of
            )
        )
    if plan.math_op:
        steps.append(f"Per row: {metric}")
    steps.append(
        f"{plan.operation} of {metric}" + (f" by {plan.group_by}" if plan.group_by else "")
    )
    if plan.minimum_rows > 1:
        steps.append(f"Keep groups with at least {plan.minimum_rows} valid records.")
    if plan.compare:
        axis = plan.compare
        steps.append(
            f"Compare {axis.column}: {axis.end} minus {axis.start}"
            + (f", divided by {axis.start} and multiplied by 100" if axis.percent else "")
        )
    if plan.group_by:
        steps.append(
            ("Lowest" if plan.ascending else "Highest") + f" first · {len(rows)} groups shown"
        )
    scalar = not plan.group_by and not plan.compare
    output = {"value": rows[0]["metric_value"]} if scalar else rows
    return dict(
        tool="query",
        operation=plan.operation,
        group_by=plan.group_by,
        metric=metric,
        column=metric,
        description=description,
        result=output,
        steps=steps,
        comparison=facts,
        warnings=warnings,
        metadata=dict(
            selected_rows=selected,
            usable_rows=usable,
            eligible_groups=len(candidates),
            truncated=len(rows) < len(candidates),
        ),
        verification="DuckDB + Pandas",
    )
