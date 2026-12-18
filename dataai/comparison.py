"""Descriptive contribution analysis of adjacent quarters in an upload."""
import re

import pandas as pd

from dataai.profiling import safe_number
from dataai.schemas import AnalysisPlan


def quarter_request(question):
    return re.fullmatch(
        r"(?:why did (\w+) (?:decrease|increase|change|fall|rise) last quarter"
        r"|compare (\w+) (?:over|for) the last two quarters)(?: by (\w+))?[?.]?",
        question.lower(),
    )


def quarter_plan(match, metadata):
    metric = match[1] or match[2]
    dates = [name for name, kind in metadata.items() if kind == "datetime"]
    if len(dates) != 1 or metadata.get(metric) != "numeric":
        return None
    if match[3] and metadata.get(match[3]) != "categorical":
        return None
    return AnalysisPlan.model_validate({"plan": {
        "tool": "trend", "date_column": dates[0], "metric": metric,
        "interval": "quarterly", "operation": "sum",
    }})


def explain_quarters(df, analysis, dimension):
    """Use observed calendar quarters and never assume the direction of change."""
    records = analysis["result"]
    analysis["warnings"].append(
        "Using the latest quarter in the file. Coverage may be partial. "
        "Differences in recorded totals do not establish causes."
    )
    if len(records) < 2 or records[-1]["absolute_change"] is None:
        return ["Two consecutive quarters with usable totals are required for comparison."]
    before, after = records[-2:]
    metric = analysis["metric"]
    delta = after["absolute_change"]
    findings = [
        f"{metric} changed by {delta:+,.2f} from {before['period']} "
        f"({before['metric_value']:,.2f}) to {after['period']} ({after['metric_value']:,.2f})."
    ]
    if not dimension:
        return findings
    quarters = df[analysis["date_column"]].dt.to_period("Q")
    last = pd.Period(after["period_start"], freq="Q")
    subset = df.loc[quarters.isin([last - 1, last])]
    if subset[metric].isna().any():
        analysis["warnings"].append("Rows with missing metrics are excluded from group totals.")
    groups = subset.groupby([dimension, quarters.loc[subset.index]], dropna=False)[metric]
    totals = groups.sum().unstack(fill_value=0)
    differences = totals[last].astype(float) - totals[last - 1].astype(float)
    ordered = differences.abs().sort_values(ascending=False)
    analysis["contributions"] = [
        {"group": "(missing)" if pd.isna(key) else str(key), "change": safe_number(value)}
        for key, value in differences.reindex(ordered.index).items()
    ]
    analysis["breakdown"] = dimension
    findings.append(
        f"Largest signed changes by {dimension} (absent groups count as zero): " +
        ", ".join(f"{row['group']} {row['change']:+,.2f}" for row in analysis["contributions"][:3])
    )
    return findings
