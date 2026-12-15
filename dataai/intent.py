"""Deterministic intent detection and planning constraints for DataAI."""

import re
from dataclasses import dataclass


# --------------------------------------------------
# Explicit calendar intervals
# --------------------------------------------------

INTERVAL_PATTERNS = {
    "daily": (
        r"\bdaily\b",
        r"\bper day\b",
        r"\bby day\b",
        r"\beach day\b",
        r"\bday by day\b",
    ),
    "weekly": (
        r"\bweekly\b",
        r"\bper week\b",
        r"\bby week\b",
        r"\beach week\b",
        r"\bweek by week\b",
    ),
    "monthly": (
        r"\bmonthly\b",
        r"\bper month\b",
        r"\bby month\b",
        r"\beach month\b",
        r"\bmonth by month\b",
    ),
    "quarterly": (
        r"\bquarterly\b",
        r"\bper quarter\b",
        r"\bby quarter\b",
        r"\beach quarter\b",
        r"\bquarter by quarter\b",
    ),
    "yearly": (
        r"\byearly\b",
        r"\bannual\b",
        r"\bannually\b",
        r"\bper year\b",
        r"\bby year\b",
        r"\beach year\b",
        r"\byear by year\b",
    ),
}


# --------------------------------------------------
# Ambiguous ranking language
# --------------------------------------------------

AMBIGUOUS_RANKING_PATTERNS = (
    r"\bbest\b",
    r"\bworst\b",
    r"\btop[- ]performing\b",
    r"\blowest[- ]performing\b",
    r"\bhighest[- ]performing\b",
    r"\bperforming well\b",
    r"\bperforming poorly\b",
    r"\bunderperforming\b",
    r"\boutperforming\b",
)


# --------------------------------------------------
# Explicit analytical metrics
# --------------------------------------------------

METRIC_PATTERNS = (
    r"\brevenue\b",
    r"\bsales\b",
    r"\bprofits?\b",
    r"\bprofitability\b",
    r"\bprofitable\b",
    r"\bincome\b",
    r"\bcosts?\b",
    r"\bexpenses?\b",
    r"\bprice\b",
    r"\bquantity\b",
    r"\bquantities\b",
    r"\bunits?\b",
    r"\bvolume\b",
    r"\bratings?\b",
    r"\bdiscounts?\b",
    r"\bmargin\b",
    r"\bsalary\b",
    r"\bsalaries\b",
    r"\bnumber of\b",
    r"\bcount\b",
)


# --------------------------------------------------
# Potential filtering language
# --------------------------------------------------

FILTER_PATTERNS = (
    r"\bin\b",
    r"\bfrom\b",
    r"\bfor\b",
    r"\bwhere\b",
    r"\bwith\b",
    r"\bhaving\b",
    r"\bon\b",
    r"\bduring\b",
    r"\bbetween\b",
    r"\bbefore\b",
    r"\bafter\b",
    r"\bsince\b",
    r"\buntil\b",
    r"\babove\b",
    r"\bbelow\b",
    r"\bover\b",
    r"\bunder\b",
    r"\bgreater than\b",
    r"\bless than\b",
    r"\bmore than\b",
    r"\bhigher than\b",
    r"\blower than\b",
    r"\bat least\b",
    r"\bat most\b",
    r"\bequal to\b",
    r"\bexcluding\b",
    r"\bexcept\b",
    r"\bonly\b",
    r"\blast\b",
    r"\bprevious\b",
    r"\bthis\b",
    r"\b(?:19|20)\d{2}\b",
    r"[<>=]",
)


# --------------------------------------------------
# Structured intent information
# --------------------------------------------------

@dataclass(frozen=True)
class QuestionIntent:
    """Represent explicit constraints extracted from a question."""

    interval: str | None
    conflicting_intervals: bool
    ambiguous_ranking: bool
    filter_indicators: bool

    def to_dict(self) -> dict:
        """Return JSON-compatible intent metadata."""

        return {
            "interval": self.interval,
            "conflicting_intervals": self.conflicting_intervals,
            "ambiguous_ranking": self.ambiguous_ranking,
            "filter_indicators": self.filter_indicators,
        }


# --------------------------------------------------
# Pattern matching
# --------------------------------------------------

def matches_any(
    text: str,
    patterns: tuple[str, ...],
) -> bool:
    """Check whether at least one approved pattern matches."""

    return any(
        re.search(pattern, text) is not None
        for pattern in patterns
    )


# --------------------------------------------------
# Interval detection
# --------------------------------------------------

def detect_intervals(
    question: str,
) -> list[str]:
    """Identify explicitly requested calendar intervals."""

    text = question.casefold()

    return [
        interval
        for interval, patterns in INTERVAL_PATTERNS.items()
        if matches_any(text, patterns)
    ]


# --------------------------------------------------
# Metric detection
# --------------------------------------------------

def contains_explicit_metric(
    question: str,
    metadata: dict[str, str],
) -> bool:
    """Check for an explicitly mentioned analytical metric."""

    text = question.casefold()

    if matches_any(text, METRIC_PATTERNS):
        return True

    for column, column_type in metadata.items():

        if column_type != "numeric":
            continue

        readable_name = column.replace("_", " ").casefold()

        pattern = (
            r"(?<!\w)"
            + re.escape(readable_name)
            + r"(?!\w)"
        )

        if re.search(pattern, text):
            return True

        if column.casefold() in text.split():
            return True

    return False


# --------------------------------------------------
# Ambiguity detection
# --------------------------------------------------

def detect_ambiguous_ranking(
    question: str,
    metadata: dict[str, str],
) -> bool:
    """Identify broad ranking requests without a clear metric."""

    text = question.casefold()

    ranking_requested = matches_any(
        text,
        AMBIGUOUS_RANKING_PATTERNS,
    )

    if not ranking_requested:
        return False

    return not contains_explicit_metric(
        question,
        metadata,
    )


# --------------------------------------------------
# Filter indicator detection
# --------------------------------------------------

def detect_filter_indicators(
    question: str,
) -> bool:
    """Detect language that may indicate a filtering condition."""

    return matches_any(
        question.casefold(),
        FILTER_PATTERNS,
    )


# --------------------------------------------------
# Main intent extraction
# --------------------------------------------------

def inspect_intent(
    question: str,
    metadata: dict[str, str],
) -> QuestionIntent:
    """Extract explicit planning constraints from a question."""

    intervals = detect_intervals(question)

    interval = (
        intervals[0]
        if len(intervals) == 1
        else None
    )

    return QuestionIntent(
        interval=interval,
        conflicting_intervals=len(intervals) > 1,
        ambiguous_ranking=detect_ambiguous_ranking(
            question,
            metadata,
        ),
        filter_indicators=detect_filter_indicators(
            question,
        ),
    )