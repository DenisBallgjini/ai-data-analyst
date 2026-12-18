# DataAI v1.0

[![DataAI tests](https://github.com/DenisBallgjini/ai-data-analyst/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/DenisBallgjini/ai-data-analyst/actions/workflows/test.yml)

Explore a CSV or Excel workbook on your Mac. Ask a question, inspect the calculation, then save an HTML report. DataAI runs the language model locally with Ollama and executes validated operations with Pandas and DuckDB.

[Download the 30-second demo](https://github.com/DenisBallgjini/ai-data-analyst/releases/download/v1.0/DataAI-v1.0-demo.mp4) · [Release notes](CHANGELOG.md) · [Upload screen](docs/welcome.png) · [Dataset profile](docs/overview.png) · [Ranking](docs/ranking.png) · [Mobile view](docs/mobile.png)

![Quarterly revenue comparison and regional changes on synthetic data](docs/comparison.png)

## What you can do

- Profile missing values and column types before asking questions.
- Filter records, rank groups, compare periods and examine correlations.
- Review matched columns, inspect the execution plan and export a standalone HTML report.

**Designed for one local user.** The app holds one dataset in memory and has no authentication. Keep it on localhost. Upload up to 10 MB, 100,000 rows and 50 columns. See [operating limits](docs/operations.md).

## Run locally

Tested with Python 3.12 on macOS and the Ollama model `llama3.2:3b`. Install [Python](https://www.python.org/downloads/) and [Ollama](https://ollama.com/download), then open the Ollama app. If you already have this repository, start in its directory and skip the clone.

```bash
git clone https://github.com/DenisBallgjini/ai-data-analyst.git
cd ai-data-analyst
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull llama3.2:3b
python app.py
```

Open [the dashboard](http://127.0.0.1:5001). If the port is busy, run `DATAAI_PORT=5010 python app.py` and use port 5010. To select a different local model, set `DATAAI_MODEL` to an installed tag shown by `ollama list`. Restart Flask and refresh the browser after configuration changes.

## Try the included sales data

Upload [sales_data.csv](examples/sales_data.csv), a synthetic dataset with 10,000 rows. The overview shows types, completeness and sample records. Open Analysis or choose a suggested question.

| Question | Reference answer |
| --- | ---: |
| What is the total revenue? | 9,915,771.63 |
| What is the total revenue in Germany? | 2,359,916.82 |
| What is the average profit in Germany? | 300.5221 |
| Which product has the highest total revenue? | Laptop · 2,306,826.67 |
| Why did revenue decrease last quarter? | Revenue rose by 740,180.67 in 2025 Q4 compared with Q3 |

For a different breakdown, try **Compare revenue over the last two quarters by product**. The comparison uses the latest quarter present in the file. The quarter may be incomplete. The application adds up changes by group and makes no causal inference. A missing quarter prevents a direct comparison. The default breakdown uses region when available with at most 50 distinct values.

Open **Execution details** to inspect the plan, elapsed time and activity. History stores the latest 20 analyses. Download reports before replacing the dataset or restarting the process.

## How a question becomes an answer

```mermaid
flowchart LR
  A[CSV or XLSX] --> B[Validation and profiling]
  B --> C[Question and metadata]
  C --> D{Explicit supported pattern?}
  D -->|Yes| E[Local rule]
  D -->|No| F[Ollama planner]
  E --> G[Pydantic and semantic validation]
  F --> G
  G -->|Valid| H[Pandas and DuckDB]
  G -->|Ambiguous| I[Clarification]
  H --> J[Calculated findings]
  J --> K[Dashboard and HTML export]
  H --> L[Local Plotly charts]
```

- **Planning** uses exact patterns for selected rankings, filtered metrics and quarter comparisons. Other questions use a structured model response. The planner can retry once. A structured query can combine filtering, arithmetic, grouping, group-size constraints, year comparisons and ranking.
- **Execution** handles descriptive statistics, grouped aggregation, filtered records, trends, Pearson correlation and IQR outliers. The model cannot submit arbitrary SQL or Python through the plan interface.
- **Explanations** come from calculated findings. Ollama can select findings to display. If selection fails, deterministic findings remain available. A failed model planning call can still prevent an answer.
- **Presentation** uses Flask, vanilla JavaScript and a locally distributed [Plotly.js 3.1.0](static/vendor/plotly.LICENSE) bundle. No chart CDN is needed at runtime.

## Conditional rates and monthly comparisons

Try these questions on a single year of flight data with numeric delay and month columns.

- **By origin, what percentage of flights with dep_delay >= 30 have arr_delay <= 0?** For each origin, the denominator counts flights meeting the departure threshold with usable arrival times. The numerator counts eligible flights arriving on time or early. Missing groups and groups with no eligible flights are omitted. Zero successes produce 0%.
- **Compare January and March average dep_delay for origin EWR.** The signed change subtracts the first mean from the second. Reversing the months reverses the sign.
- **Show average dep_delay by month for origin EWR, sorted by highest average first.** Missing measurements are excluded. When a year column exists the selected group must have a single known year.

These operations use local, constrained language patterns. They work with other columns too, for example “By region, what percentage of orders with cost <= 5 have profit < 0?” Unsupported percentage requests ask for clarification. Review the analytical plan before relying on a result.

To reproduce the flight checks, use the [nycflights13 flights CSV](https://vincentarelbundock.github.io/Rdatasets/csv/nycflights13/flights.csv) filtered to months 1–3 of 2013 (80,789 rows). Start Ollama and run `python -m benchmarks.flights /path/to/NYC-flights-Q1.csv`. The script submits eight questions through Flask and compares the results with independent calculations using Python's CSV and statistics libraries.

## v1.0 evaluation

All 232 automated tests passed locally. The following end-to-end runs used the same 15 questions on penguin measurements, taxi trips and Gapminder data. The questions and reference calculations were committed before the planner changes.

| Local model | Correct | Asked for clarification | Incorrect answers returned |
| --- | ---: | ---: | ---: |
| Llama 3.2 3B (default) | 9/15 | 6 | 0 |
| Qwen3 4B | 10/15 | 5 | 0 |

The app sometimes struggles with implied filters and unfamiliar column names. Some questions bypass the model. This small sample cannot predict accuracy on your file. See [full results and reproduction steps](docs/planner-evaluation.md).

### Earlier sales benchmarks

These are single runs on one synthetic file, using the same sample throughout development. The questions are correlated and the rules were tuned after observing failures. Results are descriptive and cannot establish general accuracy.

| Run | Correct | Local rules | Ollama plans |
| --- | ---: | ---: | ---: |
| [Before explicit ranking support](benchmarks/baseline.json) | 45/50 | 20/20 | 25/30 |
| [After ranking support](benchmarks/results.json) | 50/50 | 30/30 | 20/20 |
| [Additional phrasings](benchmarks/paraphrases.json) | 8/10 | 0 | 8/10 |

The earlier 50-case run had median planning-plus-execution times of 25 ms for rule-based questions and 765 ms for model questions, with 23,364 planning tokens in total. This excludes upload, chart rendering and optional finding selection. The two additional misses requested clarification for units sold and costs in Spain. Rephrasing with exact column names can help.

The benchmark compares the tool, metric, operation and numerical answer with Pandas reference calculations. Rankings also check the winning label. It covers five numeric columns, simple statistics, filters and top rankings. It does not evaluate arbitrary business reasoning, every supported tool or model-written prose.

```bash
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest -q
# With Ollama running, regenerate the two current result files
python -m benchmarks.run
python -m benchmarks.run --paraphrases
```

Automated tests use controlled model responses or local rules and can run without Ollama. [GitHub Actions](.github/workflows/test.yml) runs dependency checks, pytest and JavaScript syntax checks on pushes and pull requests. See [operating limits and deployment plan](docs/operations.md) for the browser checklist and hosting considerations.

## Verifying the planner across datasets

The planner matches explicit metrics, operations, grouping fields, ranking limits and filters against the uploaded schema. It uses normalized headers and checks categorical values against the data. Supported unambiguous forms compile locally. Model-generated plans also pass semantic validation before execution. The checks cover recognized requirements and cannot guarantee that every phrase was understood.

- Correlations and outliers can use the same validated row filters as grouped calculations. Inspect the displayed subset and counts.
- Row counts accept 2–12 numeric conditions connected entirely by AND or entirely by OR. Each row counts once. Mixed expressions require clarification.
- Grouped rates use separate eligibility and outcome conditions. Use actual column names when terminology is ambiguous.
- The original aggregate tool supports two filters and a single metric. Structured queries support up to 24 conditions and one grouping column. Language coverage is narrower than the plan schema. Joins and arbitrary sequences of operations remain unsupported.

For the seven original diamond questions download [Seaborn diamonds.csv](https://github.com/mwaskom/seaborn-data/blob/master/diamonds.csv) and run
`python -m benchmarks.diamonds /path/to/diamonds.csv`. The benchmark calculates reference results independently with Python's csv and statistics modules. These prompts were used in development and are regression checks. Tests in `tests/test_requirements.py` exercise other schemas, incomplete proposals and ambiguous requests.


## Multi-step questions and verification

Try these on a file with the corresponding columns.

- Which manufacturer has the largest average gap between highway and city MPG? Only include manufacturers with at least 10 records.
- For each vehicle class, how much did average highway MPG change from 1999 to 2008?

The planner matches terms against the uploaded schema, known aliases and detected values. The structured query path calculates results independently with DuckDB and pandas. A disagreement blocks the answer. Some older tools also have numerical checks. Look for an explicit verification message and inspect the matched fields and filters. Two calculations can agree on the wrong interpretation.

See the [evaluation report](docs/planner-evaluation.md) for scores on previously unseen files and instructions for reproducing the runs.

## Author

**[Denis Ballgjini](https://github.com/DenisBallgjini)** · Computer Engineering Student

I built DataAI to explore how people can ask questions about their data in everyday language and check the calculations behind each answer.
