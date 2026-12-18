"""Resolve explicit analytical requirements against the active table.

These checks apply both to locally compiled plans and to model proposals.
Unresolved language goes to the model, never to an unfiltered local shortcut.
"""
import re
from dataclasses import dataclass, field

from config import MAX_FILTERS, MAX_RESULT_ROWS
from dataai.conditional import Clarify, NUMBER, OPS, OP_PATTERN, normalize
from dataai.schemas import AnalysisPlan

OPERATIONS = {"average": "mean", "avg": "mean", "mean": "mean", "median": "median",
              "total": "sum", "sum": "sum", "maximum": "max", "minimum": "min"}
TEXT = {"categorical", "text", "identifier"}


def distinct_values(df, name):
    """Only match values present in this column, including multiword labels."""
    return {str(v).strip().casefold() for v in df[name].dropna().unique()
            if 0 < len(str(v).strip()) <= 250}


@dataclass
class Requirements:
    group: str | None = None
    metric: str | None = None
    operation: str | None = None
    sort: str | None = None
    limit: int | None = None
    filters: list = field(default_factory=list)
    pair: tuple | None = None
    complete: bool = False

    def check(self, tool, args):
        single_group = tool == "describe" and any(
            f["column"] == self.group and f["operator"] == "eq" for f in self.filters)
        if self.group and not single_group and (tool != "aggregate" or args.get("group_by") != self.group):
            raise Clarify(f"Preserve the breakdown by {self.group}.")
        if self.pair and (tool != "correlation" or
                          set(self.pair) != {args.get("column_x"), args.get("column_y")}):
            raise Clarify("Use both requested correlation columns.")
        if self.metric and (args.get("metric", args.get("column")) != self.metric
                            or args.get("operation") != self.operation):
            raise Clarify(f"Preserve the requested {self.operation} of {self.metric}.")
        if self.group and not single_group and self.sort and args.get("sort") != self.sort:
            raise Clarify("Preserve the ranking direction.")
        if self.limit and args.get("limit") != self.limit:
            raise Clarify("Preserve the requested number of groups.")
        supplied = args.get("filters", [])
        for f in self.filters:
            def same(value):
                if isinstance(f["value"], str):
                    return isinstance(value, str) and value.casefold() == f["value"]
                return value == f["value"]
            if not any(item["column"] == f["column"] and item["operator"] == f["operator"]
                       and same(item["value"]) for item in supplied):
                raise Clarify(f"Preserve the condition on {f['column']}.")
        if self.complete and len(supplied) != len(self.filters):
            raise Clarify("Do not add unrequested conditions.")

    def compile(self):
        if not self.complete:
            return None
        if self.pair:
            plan = dict(tool="correlation", column_x=self.pair[0], column_y=self.pair[1])
        elif self.metric and self.filters and not self.sort and (
                not self.group or any(f["column"] == self.group and f["operator"] == "eq"
                                      for f in self.filters)):
            plan = dict(tool="describe", column=self.metric, operation=self.operation)
        elif self.group and self.metric:
            plan = dict(tool="aggregate", group_by=self.group, metric=self.metric,
                        operation=self.operation, sort=self.sort or "descending",
                        limit=self.limit or MAX_RESULT_ROWS)
        else:
            return None
        if self.filters:
            plan["filters"] = self.filters
        return AnalysisPlan.model_validate({"plan": plan})


def extract(question, df, metadata):
    text = normalize(question, metadata)
    req = Requirements()
    if re.search(r"\bor\b(?! equal to\b)", text):
        raise Clarify("Use a row count with explicit OR conditions, or ask separate questions.")
    numeric = {n for n, kind in metadata.items() if kind == "numeric"}
    # A leading scope must match exactly one field. Multiple possible columns
    # are ambiguous even when a model would confidently choose one.
    scope = re.match(r"^(?:in|for|from) ([^,]+),\s*", text)
    if scope and len(scope[1]) <= 250:
        fields = [name for name, kind in metadata.items()
                  if kind == "categorical" and scope[1] in distinct_values(df, name)]
        if len(fields) > 1:
            raise Clarify("Name the column for the group value. It appears in multiple fields.")
        if fields:
            req.filters.append(dict(column=fields[0], operator="eq", value=scope[1]))
            text = text[scope.end():]
    text = re.sub(r"\bhow much did (?:the )?(\w+) add up to\b", r"sum \1", text)
    text = re.sub(r"\bhow much (\w+) (?:came )?from\b", r"sum \1 from", text)
    # Bind predicates before metrics so numeric thresholds never become measures.
    def bound(m):
        if m[1] not in numeric:
            return m[0]
        op = next(k for k in OPS if m[k])
        value = m.groups()[-1]
        if len(value) > 30:
            raise Clarify("Use a smaller numeric threshold.")
        req.filters.append(dict(column=m[1], operator=op,
                                value=float(value) if "." in value else int(value)))
        return " "
    text = re.sub(rf"\b(\w+)\s*(?:is )?(?:{OP_PATTERN})\s*({NUMBER})(?![\w.-])", bound, text)
    for name, kind in metadata.items():
        if kind not in TEXT or not re.search(rf"\b{re.escape(name)}\b", text):
            continue
        values = distinct_values(df, name)
        for match in list(re.finditer(rf"\b{re.escape(name)}\b", text))[::-1]:
            left, right = text[:match.start()], text[match.end():]
            start = re.match(r"\s*(?:(?:=|is\b|equals\b)\s*)?", right).end()
            # Try only spans adjacent to the named column. Never put data into a regex.
            candidates = []
            for token in re.finditer(r"[\w.-]+", right[start:]):
                value = right[start:start + token.end()].strip()
                if value in values:
                    candidates.append((value, left, right[start + token.end():]))
            for token in re.finditer(r"[\w.-]+", left):
                value = left[token.start():].strip()
                if value in values:
                    candidates.append((value, left[:token.start()], right))
            if not candidates:
                if re.match(r"\s*(?:=|equals\b)", right):
                    raise Clarify(f"Check the requested value for {name}.")
                continue
            value, prefix, suffix = max(candidates, key=lambda x: len(x[0]))
            if value in {"by", "all", "and", "or", "for", "of", "in", "the", "only"}:
                continue
            req.filters.append(dict(column=name, operator="eq", value=value))
            text = prefix + " predicate " + suffix
    if not req.filters:
        scope_end = re.search(r"\b(?:in|for|from) ([^,?]+?)(?: only)?$", text)
        if scope_end:
            fields = [name for name, kind in metadata.items()
                      if kind == "categorical" and scope_end[1] in distinct_values(df, name)]
            if len(fields) > 1:
                raise Clarify("Name the column for the group value. It appears in multiple fields.")
            if fields:
                req.filters.append(dict(column=fields[0], operator="eq", value=scope_end[1]))
                text = text[:scope_end.start()]
    if re.search(r"\b(?:not|except|excluding|without)\b", text) and req.filters:
        raise Clarify("Please specify the exclusion as a separate positive selection.")
    if len(req.filters) > MAX_FILTERS:
        raise Clarify(f"Use at most {MAX_FILTERS} conditions for this analysis.")

    text = " ".join(text.split())
    pair = re.search(r"\b(?:pearson )?correlation (?:between|of) (\w+) (?:and|with) (\w+)\b", text)
    if pair and {pair[1], pair[2]} <= numeric:
        if pair[1] == pair[2]:
            raise Clarify("Choose two different numeric columns.")
        req.pair = (pair[1], pair[2])
        text = text[:pair.start()] + text[pair.end():]
    ops = "|".join(OPERATIONS)
    measures = [(m[2], OPERATIONS[m[1]]) for m in re.finditer(
        rf"\b({ops}) (?:of )?(\w+)\b", text) if m[2] in numeric]
    if len(measures) > 1:
        raise Clarify("Please request one calculation at a time.")
    if measures:
        req.metric, req.operation = measures[0]
        text = re.sub(rf"\b(?:{ops}) (?:of )?{re.escape(req.metric)}\b", "measure", text)
    groups = []
    for m in re.finditer(r"\b(?:by|per|for each|rank|compare|top|bottom) "
                         r"(?:the )?(?:all |top \d+ |bottom \d+ |\d+ )?(\w+)", text):
        if m[1] in metadata and not (m[1] in {"month", "year", "day"} and
                                     "datetime" in metadata.values() and m[1] != "day"):
            groups.append(m[1])
    if len(set(groups)) > 1:
        raise Clarify("Choose one grouping column.")
    if groups and (req.metric or re.search(r"\bby " + re.escape(groups[0]) + r"\b", text)):
        req.group = groups[0]
        text = re.sub(rf"\b{re.escape(req.group)}\b", "dimension", text)
    top = re.search(r"\b(top|bottom) (\d+)\b", text)
    if top and req.group:
        req.limit = int(top[2])
        if not 1 <= req.limit <= MAX_RESULT_ROWS:
            raise Clarify(f"Request between 1 and {MAX_RESULT_ROWS} groups.")
        text = text.replace(top[0], top[1])
    if re.search(r"\b(?:lowest|ascending|bottom)\b", text):
        req.sort = "ascending"
    elif re.search(r"\b(?:highest|descending|top)\b", text):
        req.sort = "descending"
    # Compile only fully understood forms. Unknown words remain for Ollama.
    if req.pair and req.filters:
        text = re.sub(r"^for predicate (?:\w+ )?only,", "for predicate,", text)
    if req.pair and req.group:
        raise Clarify("Grouped correlations need separate questions for each group.")
    residual = re.sub(r"^(?:for|among) \w+ (?:with|where)\b", "", text)
    residual = re.sub(r"\b(?:what|is|was|the|only|for|show|give|me|compare|rank|all|top|bottom|"
                      r"predicate|dimension|measure|grade|grades|by|per|each|of|where|with|and|highest|"
                      r"lowest|first|sorted|descending|ascending|in|order)\b|[, ?]", "", residual)
    req.complete = not residual and bool(req.pair or (req.metric and (req.group or req.filters)))
    return req
