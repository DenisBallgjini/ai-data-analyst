"""Deterministic Plotly visualization specifications for DataAI."""

from html import escape

import numpy as np
import pandas as pd

from config import MAX_CHART_CATEGORIES


# --------------------------------------------------
# Dashboard color palette
# --------------------------------------------------

EMERALD = "#10B981"
EMERALD_LIGHT = "#34D399"
BLUE = "#60A5FA"
RED = "#F87171"
TEXT = "#E2E8F0"
MUTED = "#94A3B8"
GRID = "#243247"


# --------------------------------------------------
# Shared visualization helpers
# --------------------------------------------------

def readable_name(value: str) -> str:
    """Convert normalized identifiers into readable labels."""

    return escape(
        str(value).replace("_", " ").strip().title()
    )


def safe_label(value) -> str:
    """Escape untrusted chart labels."""

    if value is None:
        return "Missing"

    return escape(str(value))


def build_layout(
    title: str,
    x_title: str = "",
    y_title: str = "",
) -> dict:
    """Create a consistent dark-themed Plotly layout."""

    return {
        "title": {
            "text": title,
            "x": 0.02,
            "xanchor": "left",
            "font": {
                "size": 17,
                "color": TEXT,
            },
        },
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {
            "family": "Inter, Arial, sans-serif",
            "color": MUTED,
            "size": 12,
        },
        "margin": {
            "l": 65,
            "r": 30,
            "t": 65,
            "b": 65,
        },
        "xaxis": {
            "title": {"text": x_title},
            "gridcolor": GRID,
            "zerolinecolor": GRID,
            "automargin": True,
        },
        "yaxis": {
            "title": {"text": y_title},
            "gridcolor": GRID,
            "zerolinecolor": GRID,
            "automargin": True,
        },
        "hoverlabel": {
            "bgcolor": "#111C2D",
            "font": {"color": TEXT},
            "bordercolor": GRID,
        },
        "showlegend": False,
        "autosize": True,
        "height": 400,
    }


def chart_response(
    chart_type: str,
    data: list[dict],
    layout: dict,
) -> dict:
    """Return a frontend-compatible visualization specification."""

    return {
        "type": chart_type,
        "data": data,
        "layout": layout,
        "config": {
            "responsive": True,
            "displaylogo": False,
            "scrollZoom": False,
            "displayModeBar": "hover",
        },
    }


# --------------------------------------------------
# Aggregation charts
# --------------------------------------------------

def aggregation_chart(analysis: dict) -> dict:
    """Build a horizontal category ranking chart."""

    records = analysis["result"][:MAX_CHART_CATEGORIES]

    labels = [
        safe_label(row["group_value"])
        for row in records
    ]

    values = [
        row["metric_value"]
        for row in records
    ]

    metric = readable_name(analysis["metric"])
    group = readable_name(analysis["group_by"])
    operation = readable_name(analysis["operation"])

    layout = build_layout(
        title=f"{operation} of {metric} by {group}",
        x_title=metric,
    )

    layout["yaxis"]["autorange"] = "reversed"
    layout["yaxis"]["type"] = "category"

    layout["height"] = max(
        340,
        len(records) * 36 + 120,
    )

    data = [
        {
            "type": "bar",
            "orientation": "h",
            "x": values,
            "y": labels,
            "marker": {
                "color": [
                    RED
                    if value is not None and value < 0
                    else EMERALD
                    for value in values
                ],
            },
            "hovertemplate": (
                "%{y}<br>"
                "%{x:,.4~f}"
                "<extra></extra>"
            ),
        }
    ]

    return chart_response(
        "bar",
        data,
        layout,
    )


# --------------------------------------------------
# Time-series charts
# --------------------------------------------------

def trend_chart(analysis: dict) -> dict:
    """Build a chronological line chart."""

    records = analysis["result"]

    metric = readable_name(analysis["metric"])
    interval = readable_name(analysis["interval"])
    operation = readable_name(analysis["operation"])

    dates = []
    values = []

    for index, row in enumerate(records):

        if (
            index > 0
            and row["absolute_change"] is None
            and row["metric_value"] is not None
            and records[index - 1]["metric_value"] is not None
        ):
            dates.append(None)
            values.append(None)

        dates.append(row["period_start"])
        values.append(row["metric_value"])

    layout = build_layout(
        title=f"{interval} {operation} of {metric}",
        x_title="Period",
        y_title=metric,
    )

    layout["xaxis"]["type"] = "date"

    data = [
        {
            "type": "scatter",
            "mode": "lines+markers",
            "x": dates,
            "y": values,
            "connectgaps": False,
            "line": {
                "color": EMERALD,
                "width": 3,
            },
            "marker": {
                "color": EMERALD_LIGHT,
                "size": 7,
            },
            "fill": "tozeroy",
            "fillcolor": "rgba(16,185,129,0.08)",
            "hovertemplate": (
                "%{x|%d %b %Y}<br>"
                "%{y:,.4~f}"
                "<extra></extra>"
            ),
        }
    ]

    return chart_response(
        "line",
        data,
        layout,
    )


# --------------------------------------------------
# Correlation charts
# --------------------------------------------------

def correlation_chart(analysis: dict) -> dict:
    """Build a bounded scatter plot."""

    points = analysis["scatter_points"]

    column_x = readable_name(
        analysis["column_x"]
    )

    column_y = readable_name(
        analysis["column_y"]
    )

    coefficient = analysis["result"]["coefficient"]

    layout = build_layout(
        title=(
            f"{column_x} vs {column_y} "
            f"(r = {coefficient:.4f})"
        ),
        x_title=column_x,
        y_title=column_y,
    )

    data = [
        {
            "type": "scatter",
            "mode": "markers",
            "x": [point["x"] for point in points],
            "y": [point["y"] for point in points],
            "marker": {
                "size": 8,
                "color": BLUE,
                "opacity": 0.65,
            },
            "hovertemplate": (
                "X: %{x:,.4~f}<br>"
                "Y: %{y:,.4~f}"
                "<extra></extra>"
            ),
        }
    ]

    return chart_response(
        "scatter",
        data,
        layout,
    )


# --------------------------------------------------
# Numerical distribution
# --------------------------------------------------

def histogram_chart(
    analysis: dict,
    df: pd.DataFrame,
) -> dict | None:
    """Calculate histogram bins without sending raw dataset rows."""

    column = analysis["column"]

    if column not in df.columns:
        return None

    values = df[column].replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if values.empty:
        return None

    counts, edges = np.histogram(
        values.to_numpy(dtype=float),
        bins=25,
    )

    centers = (
        edges[:-1] + edges[1:]
    ) / 2

    widths = np.diff(edges)

    layout = build_layout(
        title=f"{readable_name(column)} Distribution",
        x_title=readable_name(column),
        y_title="Frequency",
    )

    layout["bargap"] = 0.04

    data = [
        {
            "type": "bar",
            "x": centers.tolist(),
            "y": counts.tolist(),
            "width": (widths * 0.96).tolist(),
            "marker": {
                "color": EMERALD,
            },
            "hovertemplate": (
                "Bin center: %{x:,.4~f}<br>"
                "Frequency: %{y:,}"
                "<extra></extra>"
            ),
        }
    ]

    return chart_response(
        "histogram",
        data,
        layout,
    )


# --------------------------------------------------
# Anomaly visualization
# --------------------------------------------------

def anomaly_chart(
    analysis: dict,
    df: pd.DataFrame,
) -> dict | None:
    """Build a box plot from calculated distribution statistics."""

    column = analysis["column"]

    if column not in df.columns:
        return None

    values = df[column].replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if values.empty:
        return None

    stats = analysis["statistics"]

    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1

    lower = q1 - stats["multiplier"] * iqr
    upper = q3 + stats["multiplier"] * iqr

    normal_values = values[
        (values >= lower)
        & (values <= upper)
    ]

    if normal_values.empty:
        return None

    label = readable_name(column)

    layout = build_layout(
        title=f"{label} Outlier Analysis",
        y_title=label,
    )

    data = [
        {
            "type": "box",
            "name": label,
            "x": [label],
            "q1": [q1],
            "median": [float(values.median())],
            "q3": [q3],
            "lowerfence": [
                float(normal_values.min())
            ],
            "upperfence": [
                float(normal_values.max())
            ],
            "marker": {"color": EMERALD},
            "line": {"color": EMERALD},
            "fillcolor": "rgba(16,185,129,0.15)",
            "boxpoints": False,
        }
    ]

    outliers = analysis["result"]

    if outliers:

        data.append({
            "type": "scatter",
            "mode": "markers",
            "name": "Returned outliers",
            "x": [label] * len(outliers),
            "y": [
                row["value"]
                for row in outliers
            ],
            "marker": {
                "color": RED,
                "size": 9,
                "opacity": 0.8,
            },
            "hovertemplate": (
                "Outlier: %{y:,.4~f}"
                "<extra></extra>"
            ),
        })

    return chart_response(
        "box",
        data,
        layout,
    )


# --------------------------------------------------
# Main visualization dispatcher
# --------------------------------------------------

def generate_visualization(
    analysis: dict,
    df: pd.DataFrame,
) -> dict | None:
    """Select an appropriate visualization for an analysis."""

    tool = analysis.get("tool")

    if tool in {"rate", "monthly_mean"}:
        rate = tool == "rate"
        return aggregation_chart({
            "group_by": analysis["group_by"] if rate else "month",
            "metric": "eligible records (%)" if rate else analysis["metric"],
            "operation": "share" if rate else "mean",
            "result": [{"group_value": r["group_value" if rate else "month"],
                        "metric_value": r["percentage" if rate else "mean"]}
                       for r in analysis["result"]],
        })

    if tool == "query" and analysis.get("group_by"):
        chart = aggregation_chart(analysis)
        chart["layout"]["title"]["text"] = safe_label(analysis["description"])
        return chart
    if tool == "aggregate":
        return aggregation_chart(analysis)

    if tool == "trend":
        return trend_chart(analysis)

    if tool == "correlation":
        return correlation_chart(analysis)

    if tool == "anomaly":
        if analysis.get("filters"):
            from dataai.filtering import matched_frame
            df = matched_frame(df, analysis["filters"])
        return anomaly_chart(analysis, df)

    if (
        tool == "describe"
        and analysis.get("column_type") == "numeric"
        and analysis.get("operation") == "summary"
    ):
        if analysis.get("filters"):
            from dataai.filtering import matched_frame
            df = matched_frame(df, analysis["filters"])
        return histogram_chart(analysis, df)

    # Individual metrics and filtered records will be
    # displayed through KPI cards and data tables.
    return None