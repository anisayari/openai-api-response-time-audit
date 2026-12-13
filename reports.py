"""Read and render historical latency exports without issuing API requests."""

import csv
from datetime import datetime
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory

from matplotlib.figure import Figure
import pandas as pd

PROMPTS = ("short", "medium", "long")


def hourly_files(directory):
    files = sorted(Path(directory).glob("dataframe-*.csv"))
    if not files:
        raise ValueError(f"No hourly dataframe files found in {directory}")
    return files


def _rows(reader, path):
    try:
        yield from reader
    except csv.Error as exc:
        raise ValueError(f"{path.name}:{reader.line_num}: malformed CSV") from exc


def read_run(path):
    """Expand both one- and multi-iteration CSVs into one row per reported slot."""
    path = Path(path)
    match = re.fullmatch(r"dataframe-(\d{10})\.csv", path.name)
    if not match:
        raise ValueError(f"{path.name}: expected dataframe-YYYYMMDDHH.csv")
    try:
        timestamp = datetime.strptime(match.group(1), "%Y%m%d%H")
    except ValueError as exc:
        raise ValueError(f"{path.name}: invalid hour") from exc

    records = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        rows = _rows(reader, path)
        header, iterations = next(rows, []), next(rows, [])
        if (
            header[:2] != ["Prompt Type", "Model"]
            or iterations[:2] != ["Iteration", ""]
            or len(header) < 3
            or len(header) != len(iterations)
        ):
            raise ValueError(f"{path.name}: invalid two-row header")
        slots = list(zip(header[2:], iterations[2:]))
        if len(set(slots)) != len(slots) or any(
            prompt not in PROMPTS or not re.fullmatch(r"[1-9]\d*", index)
            for prompt, index in slots
        ):
            raise ValueError(f"{path.name}: invalid or repeated prompt/iteration")
        models = set()
        for row in rows:
            if not row:
                continue
            prefix = f"{path.name}:{reader.line_num}"
            if len(row) != len(header) or not row[1].strip() or row[1].strip() in models:
                raise ValueError(f"{prefix}: invalid or duplicate model row")
            model = row[1].strip()
            models.add(model)
            for (prompt, index), raw in zip(slots, row[2:]):
                duration = math.nan
                if raw.strip():
                    try:
                        duration = float(raw)
                    except ValueError:
                        raise ValueError(f"{prefix}: invalid duration") from None
                    if not math.isfinite(duration) or duration < 0:
                        raise ValueError(
                            f"{prefix}: expected a finite nonnegative duration"
                        )
                records.append((timestamp, model, prompt, int(index), duration))
    if not records:
        raise ValueError(f"{path.name}: no model rows")
    return pd.DataFrame(
        records, columns=["Datetime", "Model", "Prompt Type", "Iteration", "Duration"]
    )


def compile_dataframes(directory):
    return pd.concat(
        [read_run(path) for path in hourly_files(directory)], ignore_index=True
    )


def summarize(history, *, hourly=False):
    keys = ["Model", "Prompt Type"]
    if hourly:
        keys.insert(0, "Datetime")
    durations = history.groupby(keys)["Duration"]
    stats = durations.agg(
        slots="size", measured="count", mean_s="mean", median_s="median"
    )
    stats["missing"] = stats.pop("slots") - stats["measured"]
    stats["p95_s"] = durations.quantile(0.95)
    return stats.reset_index()


def save_figure(figure, path):
    figure.tight_layout()
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        figure.savefig(temporary, format="jpg", dpi=150)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
        figure.clear()


def plot_chart(run, path):
    """Show every repetition at the center of the corresponding mean bar."""
    models = sorted(run["Model"].unique())
    figure = Figure(figsize=(14, 8))
    axis = figure.subplots()
    width = 0.25
    for offset, prompt in enumerate(PROMPTS):
        groups = run[run["Prompt Type"] == prompt].groupby("Model")["Duration"]
        means = groups.mean().reindex(models)
        positions = [index + (offset - 1) * width for index in range(len(models))]
        axis.bar(positions, means, width=width, label=prompt.capitalize())
        for x, model in zip(positions, models):
            if pd.isna(means[model]):
                axis.text(x, 0, "–", ha="center", va="bottom")
                continue
            values = groups.get_group(model).dropna()
            axis.scatter([x] * len(values), values, color="black", s=15, zorder=3)
    stamp = run["Datetime"].iloc[0].strftime("%Y-%m-%d %H:00")
    axis.set_title(f"Response time by prompt length · {stamp} UTC")
    axis.set_ylabel("Elapsed seconds")
    axis.set_xticks(range(len(models)), models, rotation=35, ha="right")
    axis.set_ylim(bottom=0)
    axis.legend(title="Bar = mean · dot = sample · – = missing")
    save_figure(figure, Path(path))


def hourly_short_means(history):
    hourly = (
        history[history["Prompt Type"] == "short"]
        .groupby(["Datetime", "Model"])["Duration"]
        .mean()
        .unstack()
        .reindex(history["Datetime"].drop_duplicates().sort_values())
    )
    # Break the chart at absent hours without allocating every hour in a
    # potentially very sparse archive. A single NaN breaks each missing span.
    step = pd.Timedelta(hours=1)
    gaps = [left + step for left, right in zip(hourly.index, hourly.index[1:]) if right - left > step]
    return hourly.reindex(hourly.index.union(gaps).sort_values()) if gaps else hourly


def plot_line_chart(history, path):
    hourly = hourly_short_means(history)
    figure = Figure(figsize=(14, 8))
    axis = figure.subplots()
    if hourly.empty or not hourly.notna().any().any():
        axis.text(
            0.5,
            0.5,
            "No short-prompt measurements",
            transform=axis.transAxes,
            ha="center",
        )
    else:
        for model in hourly.columns:
            values = hourly[model]
            if values.notna().any():
                axis.plot(hourly.index, values, label=model, marker=".", linewidth=1)
        if hourly.index[0] != hourly.index[-1]:
            axis.set_xlim(hourly.index[0], hourly.index[-1])
        axis.legend()
        figure.autofmt_xdate()
    axis.set_title("Mean short-prompt response time by model")
    axis.set_ylabel("Elapsed seconds")
    axis.set_xlabel("Hour (UTC)")
    axis.set_ylim(bottom=0)
    save_figure(figure, Path(path))


def render(history, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    latest = history["Datetime"].max()
    stamp = latest.strftime("%Y%m%d%H")
    summary = summarize(history)
    # Complete the full render first so a plot or CSV error leaves the last
    # usable report in place. Publish each file with a same-directory rename.
    with TemporaryDirectory(dir=directory, prefix=".audit-") as work:
        staging = Path(work)
        hourly = staging / f"plot-{stamp}.jpg"
        line = staging / "line_chart.jpg"
        csv_file = staging / "summary.csv"
        breakdown = staging / "hourly.csv"
        plot_chart(history[history["Datetime"] == latest], hourly)
        plot_line_chart(history, line)
        summary.to_csv(csv_file, index=False, float_format="%.6f")
        summarize(history, hourly=True).to_csv(
            breakdown, index=False, date_format="%Y-%m-%dT%H:%M:%SZ", float_format="%.6f"
        )
        outputs = (hourly, line, csv_file, breakdown)
        for file in outputs:
            if (directory / file.name).is_dir():
                raise IsADirectoryError(f"Expected a report file at {directory / file.name}")
        for file in outputs:
            file.replace(directory / file.name)
    return summary
