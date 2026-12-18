"""Compile explicit clauses into a shared relational plan.

Unsupported residual constraints cause clarification. The model cannot emit
arbitrary expressions, joins, identifiers or executable SQL.
"""

import re
from pydantic import ValidationError

from config import MAX_RESULT_ROWS
from dataai.conditional import Clarify, NUMBER, OPS, OP_PATTERN
from dataai.relational import Predicate, Query, QueryPlan, Periods
from dataai.semantics import resolve

AGGS = {
    "average": "mean",
    "avg": "mean",
    "mean": "mean",
    "median": "median",
    "total": "sum",
    "sum": "sum",
    "minimum": "min",
    "maximum": "max",
}
SYMBOLS = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "minus": "subtract",
    "plus": "add",
    "times": "multiply",
    "divided by": "divide",
}
AGG = "|".join(AGGS)
NUM_TEST = re.compile(rf"\b(\w+)\s*(?:is )?(?:{OP_PATTERN})\s*({NUMBER})(?!\w)")
SIZE = re.compile(
    r"\b(at least|more than|over|>=|>)\s*(\d+) (?:records|rows|observations|entries)\b"
)
PERIOD = re.compile(r"\b(?:from|between) (\d{4}) (?:to|and) (\d{4})\b")


def axis(metadata):
    years = [n for n, kind in metadata.items() if kind == "numeric" and n in {"year", "yr"}]
    dates = [n for n, kind in metadata.items() if kind == "datetime"]
    choices = years or dates
    if len(choices) != 1:
        raise Clarify("Provide one unambiguous year or date column.")
    return choices[0]


def parse_boolean(expression, predicates):
    """Produce bounded disjunctive normal form with AND precedence."""
    tokens = re.findall(r"p\d+|and|or|[()]", expression)
    if "".join(tokens) != re.sub(r"\s+", "", expression):
        raise Clarify("Separate filter conditions with AND or OR.")
    tokens.reverse()

    def atom():
        if not tokens:
            raise Clarify("A filter is missing.")
        token = tokens.pop()
        if token == "(":
            result = union()
            if not tokens or tokens.pop() != ")":
                raise Clarify("Close each filter parenthesis.")
            return result
        if not token.startswith("p"):
            raise Clarify("Specify a column and value for each filter.")
        return [[predicates[int(token[1:])]]]

    def intersection():
        terms = atom()
        while tokens and tokens[-1] == "and":
            tokens.pop()
            following = atom()
            if len(terms) * len(following) > 12:
                raise Clarify("Reduce the number of OR branches.")
            terms = [a + b for a in terms for b in following]
        return terms

    def union():
        terms = intersection()
        while tokens and tokens[-1] == "or":
            tokens.pop()
            terms += intersection()
        return terms

    result = union()
    if tokens:
        raise Clarify("Include a logical operator between conditions.")
    return result


def compile_query(question, df, metadata):
    resolution = resolve(question, metadata)
    text = resolution.text
    # Leave existing time series, specialized rates, and record tools intact.
    if re.search(
        r"\b(?:quarter|monthly|by month|anomal\w*|outliers?|forecast\w*|predict\w*)\b", text
    ):
        return None
    if re.search(r"\b(?:percentage|percent|share|fraction)\b|%", text) and not PERIOD.search(text):
        return None
    count = re.match(r"^(?:how many|count)\b", text)
    arithmetic = re.search(
        r"\b(?:gap|difference|minus|plus|times|divided by|product of|ratio of)\b| [*/+-] ", text
    )
    period = PERIOD.search(text)
    size = SIZE.search(text)
    if len(SIZE.findall(text)) > 1 or len(PERIOD.findall(text)) > 1:
        raise Clarify("Use one minimum group size and a single pair of periods.")
    ranking = re.search(r"\b(?:rank|highest|lowest|largest|smallest|top|bottom)\b", text)
    mixed = re.search(r"\band\b", text) and re.search(r"\bor\b", text)
    # Row counts with explanatory prose around parentheses use the existing
    # restricted count grammar. A flat mixed expression requires parentheses.
    if count and ("(" in text and not mixed and not re.search(r"(?:where|with|have) \(", text)):
        return None
    explicit_count = count and re.search(r"[<>=]|at least|at most|more than|less than", text)
    # Advanced plans are closed-world. Unknown clauses must never be dropped.
    if not (
        period
        or arithmetic
        or size
        or explicit_count
        or (ranking and (resolution.bindings or re.search(r"\b\d{4}\b", text)))
    ):
        return None
    if mixed and "(" not in text:
        raise Clarify("Parenthesize mixed AND and OR conditions to make the scope clear.")
    if re.search(r"\b(?:without|except|never|not|excluding)\b", text):
        raise Clarify("State exclusions with an explicit positive condition.")
    if re.search(r"\b(?:why|cause|caused|predict)\b", text):
        raise Clarify("Choose a descriptive statistic or comparison.")
    numeric = {n for n, k in metadata.items() if k == "numeric"}
    fields = set(metadata)
    minimum = 1
    if size:
        minimum = int(size[2]) + (size[1] in (">", "over", "more than"))
        text = text[: size.start()] + " " + text[size.end() :]
    compare = None
    if period:
        compare = Periods(
            column=axis(metadata),
            start=int(period[1]),
            end=int(period[2]),
            percent=bool(re.search(r"\bpercent(?:age)?\b|%", text)),
        )
        text = PERIOD.sub(" ", text, count=1)
    if count:
        text = re.sub(r"[?.] count each \w+ (?:only )?once$", "", text)
    if re.search(r"\bp\d+\b", text):
        raise Clarify("Rename fields or values that conflict with internal predicate labels.")
    predicates = []

    def test(name, op, value):
        predicates.append(Predicate(column=name, op=op, value=value))
        return f" p{len(predicates) - 1} "

    def numeric_test(m):
        if m[1] not in numeric:
            return m[0]
        return test(m[1], next(k for k in OPS if m[k]), float(m.groups()[-1]))

    text = NUM_TEST.sub(numeric_test, text)

    # Quantity followed by a field label, including number-word forms.
    def unit_test(m):
        if (
            m[2] not in numeric
            or m[1] in ("1", "2", "3")
            and re.search(r"(?:top|bottom|which) $", m.string[: m.start()])
        ):
            return m[0]
        return test(m[2], "eq", float(m[1]))

    text = re.sub(rf"\b({NUMBER}) (\w+)\b", unit_test, text)

    def year_filter(m):
        name = axis(metadata)
        if name not in numeric:
            raise Clarify("For a calendar filter, supply a numeric year column.")
        return test(name, "eq", int(m[1]))

    text = re.sub(r"\b((?:19|20)\d\d)\b", year_filter, text)

    def category(m):
        if metadata.get(m[1]) not in {"categorical", "text", "identifier"}:
            return m[0]
        values = set(df[m[1]].dropna().astype(str).str.casefold())
        value = (m[2] or m[3]).strip()
        if value not in values:
            raise Clarify(f"Unknown value for {m[1]}. Check the dataset profile.")
        return test(m[1], "eq", value)

    text = re.sub(r"""\b(\w+)\s*(?:=|\bis\s+)\s*(?:['"]([^'"]+)['"]|([\w.-]+))""", category, text)
    text = " ".join(text.split())
    formula = re.search(
        r"\b(gap|difference|ratio|product) (?:between|of) (\w+) (?:and|to) (\w+)\b", text
    )
    binary = re.search(r"\b(\w+) (minus|plus|times|divided by|[+*/-]) (\w+)\b", text)
    op = rhs = metric = None
    if formula:
        op = {
            "gap": "subtract",
            "difference": "subtract",
            "ratio": "divide",
            "product": "multiply",
        }[formula[1]]
        metric, rhs = formula[2], formula[3]
        text = text.replace(formula[0], "measure")
    elif binary:
        metric, op, rhs = binary[1], SYMBOLS[binary[2]], binary[3]
        text = text.replace(binary[0], "measure")
    elif arithmetic:
        raise Clarify("Name both fields and the row calculation, for example mean of A minus B.")
    if op and not {metric, rhs} <= numeric:
        raise Clarify("Select two numeric columns for the derived measure.")
    measure = re.search(rf"\b({AGG}) (?:of )?(\w+)\b", text)
    if count:
        operation = "count"
    elif measure and (measure[2] in numeric or measure[2] == "measure"):
        operation = AGGS[measure[1]]
        metric = metric or measure[2]
        text = text.replace(measure[0], " ")
    elif not (period or arithmetic or size):
        return None
    else:
        raise Clarify(
            "Specify an aggregation such as average, median or sum and its numeric field."
        )
    # Resolve each dimension from actual schema tokens, never from row order.
    words = re.findall(r"\w+", text)
    dimensions = {w for w in words if w in fields and w not in {"year", "yr"}}
    if len(dimensions) > 1:
        # The standard planner resolves implicit category values and calendar
        # filters. Never delegate a derived expression to a single-tool plan.
        if not (period or arithmetic or size or explicit_count):
            return None
        raise Clarify("Choose one grouping field or specify an explicit filter.")
    group = next(iter(dimensions), None)
    order = re.search(r"\b(?:lowest|smallest|bottom|ascending|least expensive)\b", text)
    top = re.search(r"\b(?:top|bottom|which|first) (\d+)\b", text)
    limit = (
        int(top[1]) if top else 1 if re.search(r"\bwhich\b", text) and ranking else MAX_RESULT_ROWS
    )
    if top:
        text = text.replace(top[0], " ")
    if group:
        text = re.sub(rf"\b{re.escape(group)}\b", " ", text)
    if ranking and not group:
        raise Clarify("Specify the grouping column for this ranking.")
    if count:
        text = re.sub(r"^(?:how many|count) (?:\w+ )?(?:where|with|have|satisfy|match) ", "", text)
    # Only grammatical scaffolding may remain. Reject unconsumed values or
    # thresholds rather than silently dropping a second condition.
    text = (
        re.sub(r"\b(?:for|among|of) (?:each )?\w+ (?=with |where |in )", " ", text)
        if not predicates
        else text
    )
    text = re.sub(
        r"\b(?:rows?|records?|groups?|entries|observations?|items?|orders?|vehicles?|flights?|products?|units?|"
        r"measure|what|how|many|much|was|were|does|did|is|are|has|had|have|show|give|me|"
        r"compare|classify|by|per|each|group|rank|sort|the|all|which|highest|lowest|largest|smallest|"
        r"first|descending|ascending|sorted|order|only|include|including|from|in|to|"
        r"at|among|for|with|where|whose|that|of|change|changed|increase|decrease|"
        r"percent|percentage|litres?|liters?|minutes?|hours?|dollars?)\b|[,?.%]",
        " ",
        text,
    )
    text = " ".join(text.split())
    if not predicates and text:
        if not (period or arithmetic or size or count):
            return None
        raise Clarify(f"Please clarify this part of the calculation: {text[:80]}.")
    if mixed:
        branches = parse_boolean(text, predicates)
    elif predicates:
        if re.search(r"[^\s]", re.sub(r"\bp\d+\b|\band\b|\bor\b|[()]", "", text)):
            if not (period or arithmetic or size or count):
                return None
            raise Clarify(f"Check the remaining filter text: {text[:80]}.")
        branches = [[p] for p in predicates] if re.search(r"\bor\b", text) else [predicates]
    else:
        branches = []
    try:
        query = Query(
            metric=metric,
            operation=operation,
            math_op=op,
            operand=rhs,
            group_by=group,
            minimum_rows=minimum,
            compare=compare,
            any_of=branches,
            ascending=bool(order),
            limit=limit,
        )
    except ValidationError as exc:
        raise Clarify("Check the calculation, group size, periods and ranking limit.") from exc
    query.check_fields(metadata)
    return QueryPlan(plan=query)
