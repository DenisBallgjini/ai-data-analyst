# DataAI v1.0

DataAI is a local analytics dashboard for CSV and Excel files. Ask a question in plain English, inspect the calculation and export a standalone HTML report.

## Highlights

- Profile a dataset and inspect missing values and column types.
- Combine filters, group rankings, calculate rates and compare periods.
- Inspect the selected fields, analytical plan and execution details.
- Cross-check supported calculations with pandas and DuckDB.
- Run language inference locally with Ollama.

## Getting started

Follow the [setup instructions](https://github.com/DenisBallgjini/ai-data-analyst/blob/v1.0/README.md) and try the bundled synthetic sales data. The attached 30-second demo shows two live analyses with waiting time removed.

## Scope and known limitations

This version supports one active dataset for one trusted local user. It has no authentication or persistent history. Keep it on localhost. Review the interpretation of each question before relying on an answer.

All 232 automated tests passed locally. On 15 new questions, the default Llama configuration answered nine correctly and requested six clarifications. Qwen answered ten correctly and requested five clarifications. Both runs used the same application rules. See the [evaluation report](https://github.com/DenisBallgjini/ai-data-analyst/blob/v1.0/docs/planner-evaluation.md) for methods and limitations.

GitHub Actions is inactive in this release. The repository includes a workflow template in `docs/test-workflow.yml`.
