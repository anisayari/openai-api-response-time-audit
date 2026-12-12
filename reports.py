"""Read and render historical latency exports without issuing API requests."""

import csv
from datetime import datetime
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from matplotlib.figure import Figure
import pandas as pd

PROMPTS = ("short", "medium", "long")


def hourly_files(directory):
    files = sorted(Path(directory).glob("dataframe-*.csv"))
    if not files:
        raise ValueError(f"No hourly dataframe files found in {directory}")
    return files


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
        reader = csv.reader(stream)
        header, iterations = next(reader, []), next(reader, [])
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
        for row in reader:
            if not row:
                continue
            prefix = f"{path.name}:{reader.line_num}"
            if len(row) != len(header) or not row[1].strip() or row[1] in models:
                raise ValueError(f"{prefix}: invalid or duplicate model row")
            model = row[1]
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


def summarize(history):
    durations = history.groupby(["Model", "Prompt Type"])["Duration"]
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


def plot_line_chart(history, path):
    hourly = (
        history[history["Prompt Type"] == "short"]
        .groupby(["Datetime", "Model"])["Duration"]
        .mean()
        .unstack()
    )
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
    plot_chart(history[history["Datetime"] == latest], directory / f"plot-{stamp}.jpg")
    plot_line_chart(history, directory / "line_chart.jpg")
    summary = summarize(history)
    summary.to_csv(directory / "summary.csv", index=False, float_format="%.6f")
    return summary
