"""Constrained local plans for conditional rates and calendar-month means."""
import calendar
import math
import operator
import re
from typing import Literal

import numpy as np
import pandas as pd

from config import MAX_RESULT_ROWS
from dataai.schemas import AnalysisPlan, ColumnName, StrictSchema


class Condition(StrictSchema):
    column: ColumnName
    operator: Literal["gt", "gte", "lt", "lte", "eq"]
    value: int | float


class Rate(StrictSchema):
    tool: Literal["rate"] = "rate"
    group_by: ColumnName
    eligible: Condition
    outcome: Condition


class Monthly(StrictSchema):
    tool: Literal["monthly_mean"] = "monthly_mean"
    metric: ColumnName
    dimension: ColumnName
    value: str
    months: tuple[int, int] | None = None
    sort: Literal["chronological", "descending", "ascending"] = "chronological"


class CountRows(StrictSchema):
    tool: Literal["count_rows"] = "count_rows"
    logic: Literal["and", "or"]
    conditions: list[Condition]


class LocalPlan(AnalysisPlan):
    """These operations require a complete local parse, never a model guess."""
    plan: Rate | Monthly | CountRows


class Clarify(ValueError):
    pass


OPS = {
    "gte": (operator.ge, r">=|≥|at least|no less than|greater than or equal to"),
    "lte": (operator.le, r"<=|≤|at most|no more than|less than or equal to"),
    "gt": (operator.gt, r">|more than|greater than|over|above"),
    "lt": (operator.lt, r"<|less than|under|below"),
    "eq": (operator.eq, r"=|equal to"),
}
OP_PATTERN = "|".join(f"(?P<{key}>{pattern})" for key, (_, pattern) in OPS.items())
NUMBER = r"-?\d+(?:\.\d+)?"
BOUND = re.compile(rf"(?:{OP_PATTERN})\s*(?P<number>{NUMBER})(?!\w)")


def requested_bounds(question, metadata):
    text = question.lower().replace("departure delay", "dep_delay").replace("arrival delay", "arr_delay")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    for match in BOUND.finditer(text):
        before = text[:match.start()].strip().split()
        if before and before[-1] in {"is", "was"}:
            before.pop()
        column = before[-1] if before and metadata.get(before[-1]) == "numeric" else None
        if not column and match[0].startswith("="):
            continue
        yield column, next(key for key in OPS if match[key]), float(match["number"])


def explicit_filters(question, metadata):
    """Preserve month numbers and explicit text equalities on model-planned routes."""
    text = question.casefold()
    if metadata.get("month") == "numeric":
        for number in re.findall(r"\bmonth\s+(\d{1,2})\b", text):
            yield "month", int(number)
    if "origin" in metadata:
        for code in re.findall(r"\bflights from ([A-Z]{3})\b", question):
            yield "origin", code.casefold()


def parse_condition(text, metadata):
    match = re.fullmatch(rf"(\w+) (?:is )?(?:{OP_PATTERN})\s*({NUMBER})", text)
    if not match or metadata.get(match[1]) != "numeric":
        raise Clarify("Use numeric columns and explicit thresholds for both conditions.")
    value = float(match.groups()[-1])
    if not math.isfinite(value):
        raise Clarify("Provide a finite numeric threshold.")
    return Condition(column=match[1], operator=next(k for k in OPS if match[k]), value=value)


def logical_count(text, metadata):
    """Count rows once across a flat, explicitly specified boolean expression."""
    hint = "Use explicit numeric tests joined by either AND or OR, for example count rows where a = 0 OR b = 0."
    match = re.fullmatch(r"(?:how many|count)(?: \w+)? (?:where|with|have|satisfy|match) (.+)", text)
    if not match:
        raise Clarify(hint)
    expression = match[1]
    parenthesized = re.fullmatch(
        r"(?:at least one |any )?(?:zero )?\w+ \(([^()]+)\)(?:\? count each \w+ only once)?",
        expression)
    if parenthesized:
        expression = parenthesized[1]
    if expression.startswith("(") and expression.endswith(")"):
        expression = expression[1:-1]
    connectors = set(re.findall(r"\b(and|or)\b", expression))
    if len(connectors) != 1:
        raise Clarify(hint)
    logic = connectors.pop()
    parts = expression.split(f" {logic} ")
    if not 2 <= len(parts) <= 12:
        raise Clarify(hint)
    conditions = [parse_condition(re.sub(r"(?<=\w)(?=[<>=])", " ", part), metadata)
                  for part in parts]
    if parenthesized and "zero " in parenthesized[0] and any(
            c.value != 0 or c.operator != "eq" for c in conditions):
        raise Clarify(hint)
    return CountRows(logic=logic, conditions=conditions)


def normalize(question, metadata):
    text = " ".join(question.casefold().split()).rstrip("?.")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"[$€£](?=\d)", "", text)
    aliases = {}
    for name in metadata:
        words = name.replace("_", " ")
        plural = words[:-1] + "ies" if words.endswith("y") else words + "s"
        for term in (words, plural):
            if term not in metadata:
                aliases.setdefault(term, set()).add(name)
    if aliases:
        pattern = "|".join(map(re.escape, sorted(aliases, key=len, reverse=True)))
        def bind(match):
            choices = aliases[match[0]]
            if len(choices) != 1:
                raise Clarify("Use the exact column name for " + match[0][:80] + ".")
            return next(iter(choices))
        text = re.sub(rf"\b(?:{pattern})\b", bind, text)
    return text


def generic_rate(text, metadata):
    """Separate the population and outcome before binding their numeric columns."""
    text = normalize(text, metadata)
    numeric = {n for n, t in metadata.items() if t == "numeric"}
    text = re.sub(r"^(.*?),? (?:by|for each|per) (\w+)$", r"by \2, \1", text)
    match = re.fullmatch(
        r"(?:for each|by|per) (\w+),? (?:among|of|for) (.+?), "
        r"(?:what|which) (?:percentage|percent|share|fraction|proportion|%) (.+)", text)
    if not match:
        return None
    dimension, cohort, outcome = match.groups()
    if metadata.get(dimension) not in {"categorical", "text", "identifier"}:
        raise Clarify("Select a categorical group column.")
    cohort = re.sub(r"^\w+ (?:that |which )?(?:weighing|with|where|having|weigh) ", "", cohort)
    postfix = re.fullmatch(rf"(.+? {NUMBER}) (\w+)", cohort)
    if postfix and postfix[2] in numeric:
        cohort = f"{postfix[2]} {postfix[1]}"
    outcome = re.sub(r"^(?:have|had|has|are|also have) ", "", outcome)
    # Use a synonym only when the literal field is absent and the mapping is unique.
    for family in ({"cost", "price"}, {"mass", "weight"}, {"sales", "revenue"}):
        name = outcome.split()[0]
        if name in family and name not in metadata and len(family & numeric) == 1:
            outcome = next(iter(family & numeric)) + outcome[len(name):]
    return Rate(group_by=dimension, eligible=parse_condition(cohort, metadata),
                outcome=parse_condition(outcome, metadata))


def rate_plan(text, metadata):
    parsed = generic_rate(text, metadata)
    if parsed:
        return parsed
    groups = [n for n, kind in metadata.items() if kind == "categorical"]
    numbers = [n for n, kind in metadata.items() if kind == "numeric"]
    hint = "Specify a group, eligible rows and outcome."
    if groups and len(numbers) >= 2:
        hint += f" Example: by {groups[0]}, what percentage of rows with {numbers[0]} >= 1 have {numbers[1]} > 0?"
    hint = hint[:290]
    text = normalize(text, metadata)
    text = re.sub(r"[?.]? exclude missing arrival delays$", "", text)
    text = re.sub(r"origin airports?", "origin", text)
    text = re.sub(r"\b(?:what|which) (?:%|proportion) ", "what percentage ", text)
    text = re.sub(r"\b(\d+)\+ minutes? late", r"at least \1 minutes late", text)
    text = re.sub(r"\b(\d+) minutes? or more late", r"at least \1 minutes late", text)
    text = re.sub(r"\b(?:landed|arrived|arrive) on time(?=,? (?:by|for each) |$)",
                  "arrived on time or early", text)
    text = re.sub(r"^(.*?),? (?:by|for each|per) (\w+)$", r"by \2, \1", text)
    text = re.sub(r"departure delays?", "dep_delay", text)
    text = re.sub(r"arrival delays?", "arr_delay", text)
    text = re.sub(r"depart(?:ed|ing) (.+?) minutes? late", r"with dep_delay \1", text)
    text = re.sub(r"arriv(?:ed|e|ing) on time or early(?: \(arr_delay <= 0\))?$",
                  "have arr_delay <= 0", text)
    text = re.sub(r"(\d+) (?:minutes?|mins?)\b", r"\1", text)
    match = re.fullmatch(
        r"(?:for each|by|per) (\w+),? (?:what )?(?:percentage|percent|share|fraction) "
        r"of (?:\w+ (?=(?:that|which|with|where|having|arr_delay|dep_delay) ))?(?:that |which )?(?:with |where |having )?(.+?) "
        r"(?:have|had|has|also have|also had|satisfy|meet) (.+)", text)
    if not match or metadata.get(match[1]) not in {"categorical", "text", "identifier"}:
        raise Clarify(hint)
    return Rate(group_by=match[1], eligible=parse_condition(match[2], metadata),
                outcome=parse_condition(match[3], metadata))


MONTHS = {name.lower(): i for names in (calendar.month_name, calendar.month_abbr)
          for i, name in enumerate(names) if i}
MONTH_HINT = ("Name two different months and one group, or request monthly means. "
              "Example: compare January and March average dep_delay for origin EWR.")


def month_number(token):
    name = re.fullmatch(r"([a-z]+)(?: \(month (\d+)\))?", token)
    if name and name[1] in MONTHS:
        month = MONTHS[name[1]]
        if not name[2] or int(name[2]) == month:
            return month
    numeric = re.fullmatch(r"(?:month )?(\d{1,2})", token)
    if numeric and 1 <= int(numeric[1]) <= 12:
        return int(numeric[1])
    raise Clarify(MONTH_HINT)


def monthly_plan(text, metadata):
    text = text.replace("departure delay", "dep_delay").replace("arrival delay", "arr_delay")
    text = re.sub(r"\b(mean|avg)\b", "average", text)
    text = re.sub(r"\b(?:show|give me|what is|the) ", "", text)
    text = re.sub(r"flights (?:where |from )?", "", text)
    text = re.sub(r"\borigin (?:is|=) ", "origin ", text)
    text = re.sub(r"\bfrom (\w+)$", r"for origin \1", text)
    sort = "chronological"
    order = re.search(r",? (?:sorted by )?(highest|lowest)(?: average)? first$", text)
    if order:
        sort = "descending" if order[1] == "highest" else "ascending"
        text = text[:order.start()]
    text = re.sub(r"^how (?:much )?did average (\w+) (?:for|at) (\w+) change (?:from|between) (.+)$",
                  r"compare \3 average \1 for \2", text)
    text = re.sub(r"^compare average (\w+) (?:between|in|from) (.+?) (?:at|for) (\w+)$",
                  r"compare \2 average \1 for \3", text)
    text = re.sub(r"^average (\w+) for (.+) by month$", r"average \1 by month for \2", text)
    text = re.sub(r"monthly average (\w+)", r"average \1 by month", text)
    text = re.sub(r"compare (.+?) for (\w+)\. how many minutes did average (\w+) "
                  r"change between (?:those )?months$", r"compare \1 average \3 for origin \2", text)
    text = re.sub(r"(?:compare |change in )?average (\w+) (?:for|from) (\w+) "
                  r"(?:between|from|in) (.+)", r"compare \3 average \1 for \2", text)
    pair = re.fullmatch(
        r"compare (.+?) (?:with|and|to|vs\.?|versus) (.+?) (?:for )?average (\w+) for (.+)", text)
    listing = re.fullmatch(r"average (\w+) by month for (.+)", text)
    if pair:
        months = (month_number(pair[1]), month_number(pair[2]))
        if months[0] == months[1] or order:
            raise Clarify(MONTH_HINT)
        metric, group = pair[3], pair[4]
    elif listing:
        months = None
        metric, group = listing.groups()
    else:
        raise Clarify(MONTH_HINT)
    parts = group.split()
    if len(parts) == 1 and "origin" in metadata:
        parts.insert(0, "origin")
    if (len(parts) != 2 or metadata.get(parts[0]) not in {"categorical", "text"}
            or metadata.get(metric) != "numeric" or metadata.get("month") != "numeric"):
        raise Clarify(MONTH_HINT)
    return Monthly(metric=metric, dimension=parts[0], value=parts[1], months=months, sort=sort)


def local_request(question, metadata):
    text = " ".join(question.lower().split()).rstrip("?.")
    if re.search(r"\b(?:percent(?:age)?s?|ratio|proportion|fraction|share|rate)\b|%", text):
        return rate_plan(text, metadata)
    if re.match(r"^(how many|count)\b", text) and re.search(r"\b(?:or|and)\b", text) and re.search(r"[<>=]", text):
        return logical_count(text, metadata)
    has_pair = len(re.findall(r"\b(?:" + "|".join(MONTHS) + r"|month \d+)\b",
                              re.sub(r" \(month \d+\)", "", text))) >= 2
    monthly = re.search(r"\b(?:by month|monthly average|monthly mean)\b", text)
    if "month" in metadata and (has_pair or monthly):
        return monthly_plan(text, metadata)
    return None


def calculate_rate(df, plan):
    def mask(condition):
        series = df[condition.column]
        return OPS[condition.operator][0](series, condition.value) & np.isfinite(series)

    group = df[plan.group_by]
    valid = group.notna() & mask(plan.eligible) & np.isfinite(df[plan.outcome.column])
    counts = mask(plan.outcome)[valid].groupby(group[valid]).agg(["sum", "size"])
    if counts.empty:
        raise Clarify("No eligible groups. Check the conditions.")
    if len(counts) > MAX_RESULT_ROWS:
        raise Clarify(f"Choose a grouping with at most {MAX_RESULT_ROWS} groups.")
    counts["rate"] = counts["sum"] / counts["size"] * 100
    rows = [{"group_value": str(key), "matched": int(row["sum"]),
             "eligible": int(row["size"]), "percentage": round(float(row["rate"]), 6)}
            for key, row in counts.sort_values("rate", ascending=False).iterrows()]
    return {
        "tool": "rate", "group_by": plan.group_by, "result": rows,
        "eligible": plan.eligible.model_dump(), "outcome": plan.outcome.model_dump(),
        "metadata": {"eligible_rows": int(valid.sum()), "matched_rows": int(counts["sum"].sum()),
                     "groups": len(rows)},
        "comparison": [f"{r['group_value']}: {r['matched']:,} of {r['eligible']:,} "
                       f"eligible records ({r['percentage']:.4f}%)." for r in rows[:3]],
        "warnings": ["Each group uses its own eligible records with both measurements present. "
                     "Groups without eligible records are omitted."],
    }


def calculate_monthly(df, plan):
    subset = df.loc[df[plan.dimension].astype("str").str.casefold().eq(plan.value.casefold())]
    if subset.empty:
        raise Clarify(f"No records matched the requested {plan.dimension}. Check the group value.")
    if "year" in subset and (subset.year.isna().any() or subset.year.nunique() != 1):
        raise Clarify("Select data from exactly one year before comparing calendar months.")
    if not subset.month.dropna().isin(range(1, 13)).all():
        raise Clarify("The month column must contain numbers from 1 to 12.")
    values = subset[plan.metric].where(np.isfinite(subset[plan.metric]))
    groups = values.groupby(subset.month).agg(["mean", "count", "size"])
    if plan.months:
        groups = groups.reindex(list(plan.months))
    elif plan.sort != "chronological":
        groups = groups.sort_values("mean", ascending=plan.sort == "ascending")
    if groups.empty or groups["mean"].isna().any():
        raise Clarify("No usable measurements for one or more requested months. Check the group and months.")
    rows = [{"month": calendar.month_name[int(i)], "mean": round(float(r["mean"]), 6),
             "valid_count": int(r["count"]), "record_count": int(r["size"])}
            for i, r in groups.iterrows()]
    facts = [f"{r['month']}: mean {plan.metric} was {r['mean']:,.4f}." for r in rows[:3]]
    summary = {}
    if plan.months:
        delta = float(groups["mean"].iloc[1] - groups["mean"].iloc[0])
        summary["change"] = round(delta, 6)
        facts.insert(0, f"From {rows[0]['month']} to {rows[1]['month']}, "
                     f"mean {plan.metric} changed by {delta:+,.4f}.")
    return {
        "tool": "monthly_mean", "metric": plan.metric, "result": rows, "summary": summary,
        "filters": [{"column": plan.dimension, "operator": "eq", "value": plan.value}],
        "comparison": facts, "metadata": {"months": len(rows), "valid_rows": int(groups["count"].sum())},
        "warnings": ["Means exclude missing measurements and missing month labels."],
    }
