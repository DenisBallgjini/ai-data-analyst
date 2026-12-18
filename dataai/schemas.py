"""Structured AI analysis plans and validation for DataAI."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from config import (
    DEFAULT_RESULT_LIMIT,
    MAX_FILTERS,
    MAX_RESULT_ROWS,
)


# --------------------------------------------------
# Shared field types
# --------------------------------------------------

ColumnName = Annotated[
    str,
    Field(
        min_length=1,
        max_length=128,
    ),
]


ResultLimit = Annotated[
    int,
    Field(
        ge=1,
        le=MAX_RESULT_ROWS,
    ),
]


ResponseMessage = Annotated[
    str,
    Field(
        min_length=1,
        max_length=300,
    ),
]


FilterText = Annotated[
    str,
    Field(
        min_length=1,
        max_length=250,
    ),
]


SortDirection = Literal[
    "ascending",
    "descending",
]


AggregationOperation = Literal[
    "sum",
    "mean",
    "count",
    "min",
    "max",
    "median",
]


TimeInterval = Literal[
    "daily",
    "weekly",
    "monthly",
    "quarterly",
    "yearly",
]


DescribeOperation = Literal[
    "summary",
    "count",
    "missing",
    "unique",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "q1",
    "q3",
]


FilterOperator = Literal[
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
]


AnomalyDirection = Literal[
    "both",
    "upper",
    "lower",
]


# --------------------------------------------------
# Strict base schema
# --------------------------------------------------

class StrictSchema(BaseModel):
    """Base schema for all AI-generated analytical requests."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
        allow_inf_nan=False,
        validate_default=True,
    )


# --------------------------------------------------
# Shared filter condition
# --------------------------------------------------

class FilterCondition(StrictSchema):
    """Represent one validated filtering condition."""

    column: ColumnName
    operator: FilterOperator
    value: FilterText | int | float | bool


FilterList = Annotated[
    list[FilterCondition],
    Field(
        min_length=1,
        max_length=MAX_FILTERS,
    ),
]


# --------------------------------------------------
# Tool 01 — Descriptive statistics
# --------------------------------------------------

class DescribePlan(StrictSchema):
    """Plan a descriptive statistical calculation."""

    tool: Literal["describe"]

    column: ColumnName

    operation: DescribeOperation = "summary"
    filters: FilterList | None = None


# --------------------------------------------------
# Tool 02 — Aggregation and ranking
# --------------------------------------------------

class AggregatePlan(StrictSchema):
    """Plan a grouped aggregation or ranking."""

    tool: Literal["aggregate"]

    group_by: ColumnName

    metric: ColumnName

    operation: AggregationOperation = "sum"

    sort: SortDirection = "descending"

    limit: ResultLimit = DEFAULT_RESULT_LIMIT

    filters: FilterList | None = None

    @model_validator(mode="after")
    def validate_distinct_columns(self):
        """Require different grouping and metric columns."""

        if self.group_by == self.metric:
            raise ValueError(
                "Grouping and metric columns must be different."
            )

        return self


# --------------------------------------------------
# Tool 03 — Record filtering
# --------------------------------------------------

class FilterPlan(StrictSchema):
    """Plan record filtering and optional sorting."""

    tool: Literal["filter"]

    filters: FilterList

    sort_by: ColumnName | None = None

    sort: SortDirection = "descending"

    limit: ResultLimit = DEFAULT_RESULT_LIMIT


# --------------------------------------------------
# Tool 04 — Time-series analysis
# --------------------------------------------------

class TrendPlan(StrictSchema):
    """Plan chronological aggregation and trend analysis."""

    tool: Literal["trend"]

    date_column: ColumnName

    metric: ColumnName

    interval: TimeInterval = "monthly"

    operation: AggregationOperation = "sum"

    filters: FilterList | None = None

    @model_validator(mode="after")
    def validate_distinct_columns(self):
        """Require different date and metric columns."""

        if self.date_column == self.metric:
            raise ValueError(
                "Date and metric columns must be different."
            )

        return self


# --------------------------------------------------
# Tool 05 — Pearson correlation
# --------------------------------------------------

class CorrelationPlan(StrictSchema):
    """Plan a Pearson correlation calculation."""

    tool: Literal["correlation"]

    column_x: ColumnName

    column_y: ColumnName
    filters: FilterList | None = None

    @model_validator(mode="after")
    def validate_distinct_columns(self):
        """Require two different correlation columns."""

        if self.column_x == self.column_y:
            raise ValueError(
                "Correlation requires two different columns."
            )

        return self


# --------------------------------------------------
# Tool 06 — Anomaly detection
# --------------------------------------------------

class AnomalyPlan(StrictSchema):
    """Plan statistical outlier detection."""

    tool: Literal["anomaly"]

    column: ColumnName

    filters: FilterList | None = None

    direction: AnomalyDirection = "both"

    limit: ResultLimit = DEFAULT_RESULT_LIMIT


# --------------------------------------------------
# Clarification and unsupported requests
# --------------------------------------------------

class ClarificationPlan(StrictSchema):
    """Request clarification for an ambiguous question."""

    tool: Literal["clarify"]

    message: ResponseMessage


class UnsupportedPlan(StrictSchema):
    """Explain why a request cannot be executed."""

    tool: Literal["unsupported"]

    message: ResponseMessage


# --------------------------------------------------
# Unified AI response schema
# --------------------------------------------------

PlanType = (
    DescribePlan
    | AggregatePlan
    | FilterPlan
    | TrendPlan
    | CorrelationPlan
    | AnomalyPlan
    | ClarificationPlan
    | UnsupportedPlan
)


class AnalysisPlan(StrictSchema):
    """Represent one structured AI planning response."""

    plan: PlanType

    @property
    def tool_name(self) -> str:
        """Return the selected analytical tool."""

        return self.plan.tool

    @property
    def is_executable(self) -> bool:
        """Identify plans intended for analytical execution."""

        return self.plan.tool not in {
            "clarify",
            "unsupported",
        }

    def get_arguments(self) -> dict:
        """Return validated arguments without the tool name."""

        if not self.is_executable:
            raise ValueError(
                "Non-executable plans have no analytical arguments."
            )

        return self.plan.model_dump(
            exclude={"tool"},
            exclude_none=True,
        )


# --------------------------------------------------
# JSON schema generation
# --------------------------------------------------

def get_analysis_schema() -> dict:
    """Generate the JSON schema for structured LLM output."""

    return AnalysisPlan.model_json_schema()


# --------------------------------------------------
# AI response parsing
# --------------------------------------------------

def parse_analysis_plan(
    response: str,
) -> AnalysisPlan:
    """Parse and validate a JSON analysis plan."""

    if not isinstance(response, str):
        raise ValueError(
            "The AI response must be a JSON string."
        )

    if not response.strip():
        raise ValueError(
            "The AI response is empty."
        )

    return AnalysisPlan.model_validate_json(response)