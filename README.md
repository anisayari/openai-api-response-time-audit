# OpenAI API response time audit

Compare end-to-end response times for short, medium and long prompts. The checked-in exports describe the observations made in October and November 2023.

## Reproduce the analysis offline

Use Python 3.10+ and install the plotting libraries. No OpenAI key or SDK is needed for these commands.

```sh
python -m pip install pandas matplotlib
python main.py --offline
python -m unittest -v
```

The default offline output directory is `reports/`. Use `--results DIR` to read another archive and `--output DIR` to choose another report directory.

- `summary.csv` contains the count, mean, median, 95th percentile and missing slots for each model and prompt length. Each successful request contributes once.
- `hourly.csv` breaks down the same statistics by UTC hour, model and prompt length. A row with zero measurements has blank latency statistics. An absent row means no slots were recorded for that combination. Use `summary.csv` for overall percentiles since hourly percentiles cannot be averaged.
- `plot-YYYYMMDDHH.jpg` shows the latest hour. Each dot represents an iteration. A dash means no valid result.
- `line_chart.jpg` shows the hourly mean of all short-prompt iterations for each model. Missing hours break the line so the chart does not imply continuous measurements.

The [archived summary](results/summary.csv) covers 411 hourly CSVs with 9,705 measured durations and 198 blank cells. Blank cells are excluded from averages. A model omitted entirely from an export has no recorded slots for that hour. The two CSV header rows describe prompt length and iteration. Both single and repeated iterations are supported.

## Historical collector

Running `python main.py` without `--offline` invokes the original Chat Completions benchmark and **can incur API costs**. It uses `OPENAI_API_KEY` from the environment, eight historical model IDs and three prompts per iteration. This collector targets the legacy Python SDK interface. Some historical snapshots have been retired. Check SDK and model availability before running it. No model is substituted automatically. Timings cover full responses up to 150 tokens. The audit does not measure time to first token or throughput. An all-failed collection stops before replacing the hourly export.

A second run in the same UTC hour reuses its existing CSV and makes no new
requests. The collector reserves the hour with a hidden
`.dataframe-YYYYMMDDHH.csv.pending` file before contacting the API. Concurrent
processes sharing the same results directory cannot both collect that hour.
Separate checkouts do not share this protection. If the process is killed,
confirm that no collector is running and inspect the pending file before moving
it outside the results directory. A retry can incur new charges.

The charts and both CSV reports are prepared in a temporary directory. If rendering or
CSV generation fails, the previous report stays in place. Each completed file
is then replaced individually. Use `--offline` to rebuild from the hourly CSVs
without repeating requests.

## Latest archived plots

<!-- PLOT-PLACEHOLDER-START -->
![result](https://github.com/anisayari/openai-api-response-time-audit/blob/main/results/plot-2023110616.jpg?raw=true)
![line chart](https://github.com/anisayari/openai-api-response-time-audit/blob/main/results/line_chart.jpg?raw=true)
<!-- PLOT-PLACEHOLDER-END -->
