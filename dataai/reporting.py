"""Standalone HTML analysis report generation for DataAI."""

import json
from datetime import datetime, timezone

from jinja2 import Environment


# --------------------------------------------------
# Report rendering environment
# --------------------------------------------------

REPORT_ENVIRONMENT = Environment(
    autoescape=True,
    trim_blocks=True,
    lstrip_blocks=True,
)


# --------------------------------------------------
# Standalone report template
# --------------------------------------------------

REPORT_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">

<head>
    <meta charset="UTF-8">

    <meta
        name="viewport"
        content="width=device-width, initial-scale=1.0"
    >

    <meta
        http-equiv="Content-Security-Policy"
        content="default-src 'none'; style-src 'unsafe-inline';
                 base-uri 'none'; form-action 'none'"
    >

    <title>DataAI — Analysis Report</title>

    <style>

        * {
            box-sizing: border-box;
        }

        body {
            margin: 0;
            background: #f1f5f9;
            color: #172033;
            font-family: Arial, Helvetica, sans-serif;
            line-height: 1.6;
        }

        .report {
            max-width: 1050px;
            margin: 40px auto;
            padding: 48px;
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 18px;
        }

        header {
            padding-bottom: 28px;
            border-bottom: 2px solid #10b981;
        }

        .brand {
            font-size: 30px;
            font-weight: 800;
            letter-spacing: -1px;
            color: #0f172a;
        }

        .brand span {
            color: #059669;
        }

        .subtitle {
            color: #64748b;
            font-size: 14px;
        }

        h1 {
            font-size: 27px;
            line-height: 1.3;
            margin-bottom: 12px;
        }

        h2 {
            font-size: 19px;
            margin-top: 32px;
            margin-bottom: 14px;
            color: #0f172a;
        }

        .metadata {
            color: #64748b;
            font-size: 13px;
            overflow-wrap: anywhere;
        }

        .question {
            padding: 20px;
            background: #f0fdf4;
            border-left: 4px solid #10b981;
            border-radius: 8px;
            font-size: 17px;
            font-weight: 600;
            overflow-wrap: anywhere;
        }

        .metrics {
            display: grid;
            grid-template-columns: repeat(
                auto-fit,
                minmax(150px, 1fr)
            );
            gap: 12px;
        }

        .metric {
            padding: 18px;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            background: #f8fafc;
        }

        .metric-label {
            color: #64748b;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: .5px;
        }

        .metric-value {
            font-size: 21px;
            font-weight: 700;
            color: #0f172a;
            overflow-wrap: anywhere;
        }

        .finding {
            margin: 10px 0;
            padding: 14px 18px;
            border-radius: 10px;
            border: 1px solid #d1fae5;
            background: #f0fdf4;
            overflow-wrap: anywhere;
        }

        .warning {
            margin: 10px 0;
            padding: 14px 18px;
            border-radius: 10px;
            background: #fffbeb;
            border: 1px solid #fde68a;
            color: #92400e;
            overflow-wrap: anywhere;
        }

        .table-container {
            overflow-x: auto;
        }

        table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }

        th {
            padding: 12px;
            background: #0f172a;
            color: white;
            text-align: left;
            white-space: nowrap;
        }

        td {
            padding: 11px 12px;
            border-bottom: 1px solid #e2e8f0;
            overflow-wrap: anywhere;
        }

        tr:nth-child(even) {
            background: #f8fafc;
        }

        pre {
            padding: 18px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            font-size: 12px;
        }

        footer {
            margin-top: 44px;
            padding-top: 20px;
            border-top: 1px solid #e2e8f0;
            font-size: 12px;
            color: #64748b;
        }

        @media (max-width: 650px) {
            .report {
                margin: 0;
                padding: 20px;
                border-radius: 0;
            }
        }

        @media print {
            body {
                background: white;
            }

            .report {
                margin: 0;
                padding: 0;
                border: none;
                max-width: none;
            }

            .metric,
            .finding,
            .warning,
            tr {
                break-inside: avoid;
            }

            h2 {
                break-after: avoid;
            }

            th {
                color: black;
                background: #e2e8f0;
            }
        }

    </style>
</head>

<body>

<main class="report">

    <header>
        <div class="brand">Data<span>AI</span></div>

        <div class="subtitle">
            Intelligent Data Analyst
        </div>

        <h1>Analysis Report</h1>

        <div class="metadata">
            Generated {{ generated_at }}<br>
            Dataset: {{ dataset_name }}<br>
            Analysis ID: {{ analysis_id }}
        </div>
    </header>

    <section>
        <h2>Analysis question</h2>

        <div class="question">
            {{ question }}
        </div>
    </section>

    <section>
        <h2>Dataset overview</h2>

        <div class="metrics">

            {% for label, value in overview.items() %}

            <div class="metric">
                <div class="metric-label">
                    {{ label }}
                </div>

                <div class="metric-value">
                    {{ value }}
                </div>
            </div>

            {% endfor %}

        </div>
    </section>

    {% if findings %}

    <section>
        <h2>Key findings</h2>

        {% for finding in findings %}

        <div class="finding">
            {{ finding }}
        </div>

        {% endfor %}

    </section>

    {% endif %}

    <section>
        <h2>Calculated results</h2>
        {% if verification %}<p>Numerical check passed · {{ verification }}</p>{% endif %}
        {% if steps %}
        <ol>{% for step in steps %}<li>{{ step }}</li>{% endfor %}</ol>
        {% endif %}

        {% if rows %}

        <div class="table-container">

            <table>

                <thead>
                    <tr>

                        {% for column in columns %}
                        <th>{{ column }}</th>
                        {% endfor %}

                    </tr>
                </thead>

                <tbody>

                    {% for row in rows %}

                    <tr>
                        {% for value in row %}
                        <td>{{ value }}</td>
                        {% endfor %}
                    </tr>

                    {% endfor %}

                </tbody>

            </table>

        </div>

        {% else %}

        <p>No matching records were returned.</p>

        {% endif %}

        {% if truncated %}

        <p class="metadata">
            This report shows a limited selection of results.
        </p>

        {% endif %}

    </section>

    {% if contributions %}
    <section>
        <h2>Quarterly change by {{ breakdown }}</h2>
        <table>
            <thead><tr><th>Group</th><th>Change</th></tr></thead>
            <tbody>
            {% for entry in contributions %}
                <tr><td>{{ entry.group }}</td><td>{{ entry.change }}</td></tr>
            {% endfor %}
            </tbody>
        </table>
    </section>
    {% endif %}

    {% if warnings %}

    <section>
        <h2>Data quality and limitations</h2>

        {% for warning in warnings %}

        <div class="warning">
            {{ warning }}
        </div>

        {% endfor %}

    </section>

    {% endif %}

    <section>
        <h2>Analysis method</h2>

        <pre>{{ plan }}</pre>
    </section>

    <section>
        <h2>Execution metrics</h2>

        <div class="metrics">

            {% for label, value in metrics.items() %}

            <div class="metric">

                <div class="metric-label">
                    {{ label }}
                </div>

                <div class="metric-value">
                    {{ value }}
                </div>

            </div>

            {% endfor %}

        </div>
    </section>

    <footer>
        Generated locally using DataAI.
        Analytical results are calculated through controlled
        Python and SQL operations. Statistical associations
        do not establish causation.
    </footer>

</main>

</body>
</html>
"""


# --------------------------------------------------
# Report formatting
# --------------------------------------------------

def format_value(value) -> str:
    """Convert analytical values into readable report cells."""

    if value is None:
        return "—"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, int):
        return f"{value:,}"

    if isinstance(value, float):
        return f"{value:,.6f}".rstrip("0").rstrip(".")

    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            ensure_ascii=False,
        )

    return str(value)


def readable_name(value: str) -> str:
    """Convert field identifiers into readable labels."""

    return str(value).replace("_", " ").title()


# --------------------------------------------------
# Result table conversion
# --------------------------------------------------

def build_result_table(
    analysis: dict,
) -> tuple[list[str], list[list[str]]]:
    """Convert supported analytical outputs into report tables."""

    result = analysis.get("result")

    if isinstance(result, dict):

        columns = ["Metric", "Value"]

        rows = [
            [
                readable_name(key),
                format_value(value),
            ]
            for key, value in result.items()
        ]

        return columns, rows

    if not isinstance(result, list) or not result:
        return [], []

    if analysis.get("tool") == "anomaly":

        columns = [
            "Row",
            "Value",
            "Direction",
            "Distance (IQR)",
        ]

        rows = [
            [
                format_value(item["row_number"]),
                format_value(item["value"]),
                format_value(item["direction"]),
                format_value(item["distance_iqr"]),
            ]
            for item in result
        ]

        return columns, rows

    keys = list(result[0].keys())

    columns = [
        readable_name(key)
        for key in keys
    ]

    rows = [
        [
            format_value(record.get(key))
            for key in keys
        ]
        for record in result
    ]

    return columns, rows


# --------------------------------------------------
# Main report generator
# --------------------------------------------------

def generate_report(
    response: dict,
    dataset_name: str,
    profile: dict,
    insights: dict | None = None,
) -> str:
    """Generate a standalone HTML report for a completed analysis."""

    if response.get("status") != "success":
        raise ValueError(
            "Reports require a successful analysis."
        )

    analysis = response.get("analysis")

    if not isinstance(analysis, dict):
        raise ValueError(
            "The analytical result is missing."
        )

    dataset_overview = profile.get("overview", {})

    overview = {
        "Records": format_value(
            dataset_overview.get("rows")
        ),
        "Columns": format_value(
            dataset_overview.get("columns")
        ),
        "Missing values": format_value(
            dataset_overview.get("missing_values")
        ),
        "Completeness": (
            f"{dataset_overview.get('completeness_percentage', 0)}%"
        ),
    }

    raw_metrics = response.get("metrics", {})

    metrics = {
        "Tool": readable_name(
            analysis.get("tool", "Unknown")
        ),
        "Planning": (
            f"{raw_metrics.get('planning_time_ms', 0):,.2f} ms"
        ),
        "Execution": (
            f"{raw_metrics.get('execution_time_ms', 0):,.2f} ms"
        ),
        "Pipeline duration": (
            f"{raw_metrics.get('total_time_ms', 0):,.2f} ms"
        ),
        "Planning tokens": format_value(
            raw_metrics.get("total_tokens", 0)
        ),
    }

    findings = []

    if insights:

        findings = [
            item["text"]
            for item in insights.get("findings", [])
        ]

        insight_metrics = insights.get("metrics", {})

        metrics["Insights"] = (
            f"{insight_metrics.get('generation_time_ms', 0):,.2f} ms"
        )

    columns, rows = build_result_table(analysis)

    template = REPORT_ENVIRONMENT.from_string(
        REPORT_TEMPLATE
    )

    return template.render(
        generated_at=datetime.now(
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M UTC"),
        dataset_name=dataset_name,
        analysis_id=response.get("analysis_id", ""),
        question=response.get("question", ""),
        overview=overview,
        findings=findings,
        verification=analysis.get("verification"),
        steps=analysis.get("steps", []),
        contributions=analysis.get("contributions", []),
        breakdown=analysis.get("breakdown", ""),
        columns=columns,
        rows=rows,
        truncated=analysis.get(
            "metadata", {}
        ).get("truncated", False),
        warnings=response.get("warnings", []),
        plan=json.dumps(
            response.get("plan", {}),
            indent=4,
            ensure_ascii=False,
        ),
        metrics=metrics,
    )