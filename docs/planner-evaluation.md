# How well does the planner generalize?

I committed the [15 questions and reference calculations](../benchmarks/holdout.py) at `0433baa` before implementing the planner changes. I ran the application at `211c8b8` without adjusting it between models. The same developer designed the tests and the implementation. This is a small internal evaluation, and these questions now count as development data.

The scorer compares numbers to independent calculations on the source CSVs. Grouped results must contain the right groups and values in rank order, allowing ties. A clarification earns no credit. Each question gets one submission with the application's normal internal retries. Some questions take a local rule path without consulting the configured model.

## First attempts on new data

| Configuration | Penguins | Taxis | Gapminder | Correct | Clarifications | Wrong numbers returned |
| --- | --- | --- | --- | --- | --- | --- |
| [Llama 3.2 3B](../benchmarks/first-attempt.json) | 3/5 | 2/5 | 4/5 | 9/15 | 6 | 0 |
| [Qwen3 4B](../benchmarks/qwen-holdout.json) | 4/5 | 2/5 | 4/5 | 10/15 | 5 | 0 |

Qwen resolved “heaviest” to body mass. Both configurations struggled with a female-only ranking, a passenger threshold, a per-trip ratio excluding zero fares, an implicit toll condition and the abbreviated life expectancy field. The local planner stopped the exclusion and year comparison before model inference. A general solution needs to let the model propose a structured query for unresolved language, with validation of every requested condition before execution. Numerical verification alone cannot catch a missing condition.

The separate ten-question model trial scored 10/10 for both [Llama](../benchmarks/llama3.2-3b.json) and [Qwen](../benchmarks/qwen3-4b.json). Median times were 2.06 and 4.35 seconds respectively. Llama remains the default given the latency and limited evidence. To prioritize the best observed coverage locally, run `DATAAI_MODEL=qwen3:4b python app.py` with Qwen installed.

## Reproduce the evaluation

Save [penguins.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv), [taxis.csv](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv), [gap.csv](https://raw.githubusercontent.com/plotly/datasets/master/gapminderDataFiveYear.csv) and [mpg.csv](https://vincentarelbundock.github.io/Rdatasets/csv/ggplot2/mpg.csv) in a directory named `inputs`. The JSON reports include SHA-256 hashes for checking source revisions. Start Ollama with both models installed and run from the project root in the active virtual environment. Choose new output filenames for each run.

```sh
DATAAI_MODEL=llama3.2:3b python -m benchmarks.evaluate inputs llama-run.json
DATAAI_MODEL=qwen3:4b python -m benchmarks.evaluate inputs qwen-run.json
DATAAI_MODEL=llama3.2:3b python -m benchmarks.vehicles inputs vehicles-run.json
```

## Development checks

The [EPA run](../benchmarks/epa.json) scored 8/8 after development on those questions. The vocabulary includes explicit mappings for abbreviated vehicle fields such as hwy and cty. Other development runs passed 8/8 flight questions, 7/7 diamond questions, 50/50 standard sales questions and 9/10 sales paraphrases. The remaining paraphrase asked for total units sold using quantity and received a clarification. These checks cover known behavior.
