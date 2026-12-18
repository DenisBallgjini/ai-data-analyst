# Local operation and hosting plan

## Current boundary

Run a single Flask process on loopback for one trusted local user. All tabs and clients reaching that process share one dataset and history. Replacing the dataset or removing it clears that history. Restarting loses in-memory data. Downloaded reports remain on disk. A request header and origin check do not provide user authentication.

Keep Ollama on the same machine. The planner receives questions and column metadata, and the optional finding selector may receive calculated values and labels. Keep sensitive data out of screenshots, benchmarks, logs and source control. The bundled CSV is synthetic.

## Limits

The defaults in [config.py](../config.py) accept UTF-8 CSV and XLSX files up to 10 MB, 100,000 rows and 50 columns. The DataFrame memory limit is 100 MB. The expanded workbook limit is 50 MB. Results are limited to 100 rows and charts to 20 categories. Questions have a 500-character limit. The dashboard reads one active dataset at a time.

CSV ingestion preserves common ID and code fields as strings. Check the preview for unexpected types. Excel numeric cells formatted with leading zeros can lose display formatting. Use actual text cells for identifiers. Automatic date recognition is conservative. Review inferred dates before comparing periods.

## Manual release check

1. Start Ollama and Flask. Check the model indicator and load the bundled CSV. Verify 10,000 rows and 12 columns.
2. Ask for the average profit in Germany. Expect 300.5221. Ask which product has the highest total revenue and verify the chart and Laptop result.
3. Compare the last two quarters by region. Check that the signed changes sum to the total within rounding.
4. Reopen a history item and download its HTML. Verify the question, values and warnings offline.
5. Check the same flow at 390 px width. Remove the dataset and verify history clears.
6. Try an invalid file, duplicate headers, missing model and unavailable port. Confirm an actionable error appears and a failed upload leaves the previous dataset in place.

## Public demonstration

For a public portfolio, share the recorded walkthrough and synthetic examples. Keep arbitrary uploads local until the service has separate authenticated user storage, ownership checks on every operation, expiring records, resource quotas, cancellation and retention controls. Use a production WSGI server behind TLS with trusted hosts and origins configured for the deployment. Move shared state out of the Flask process before adding workers. Verify cross-user isolation and concurrent upload, analysis and removal in staging. Measure queue latency and inference capacity before opening access.
