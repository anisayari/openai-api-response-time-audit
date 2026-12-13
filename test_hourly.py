"""Offline-only checks using temporary synthetic exports."""

import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from reports import compile_dataframes, hourly_short_means, read_run, render


class HourlyTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_truncated_quoted_value_cannot_be_counted_as_a_measurement(self):
        path = self.directory / "dataframe-2026050101.csv"
        path.write_text('Prompt Type,Model,short\nIteration,,1\n0,example,"1.2')
        with self.assertRaisesRegex(ValueError, path.name + ":3"):
            read_run(path)

    def test_short_trend_includes_hours_with_only_other_prompts(self):
        for hour, prompt in enumerate(["long", "short", "medium", "long"]):
            (self.directory / f"dataframe-202605010{hour}.csv").write_text(
                f"Prompt Type,Model,{prompt}\nIteration,,1\n0,sample,3\n"
            )
        trend = hourly_short_means(compile_dataframes(self.directory))
        assert list(trend.index) == [datetime(2026, 5, 1, h) for h in range(4)]
        assert trend["sample"].isna().tolist() == [True, False, True, True]

    def test_hourly_export_separates_failures_from_absent_slots(self):
        (self.directory / "dataframe-2026050101.csv").write_text(
            "Prompt Type,Model,short,short,short\nIteration,,1,2,3\n0,a,0,,8\n1,b,,,\n"
        )
        (self.directory / "dataframe-2026050103.csv").write_text(
            "Prompt Type,Model,long\nIteration,,1\n0,a,2\n"
        )
        overall = render(compile_dataframes(self.directory), self.directory)
        with (self.directory / "hourly.csv").open(newline="") as stream:
            measured, failed, long = list(csv.DictReader(stream))
        assert measured["Datetime"] == "2026-05-01T01:00:00Z"
        assert measured["Model"] == "a"
        assert measured["Prompt Type"] == "short"
        assert measured["measured"] == "2" and measured["missing"] == "1"
        assert float(measured["mean_s"]) == float(measured["median_s"]) == 4
        self.assertAlmostEqual(float(measured["p95_s"]), 7.6)
        assert failed["measured"] == "0" and failed["missing"] == "3"
        assert failed["mean_s"] == failed["p95_s"] == ""
        assert long["Datetime"] == "2026-05-01T03:00:00Z"
        assert long["Prompt Type"] == "long"
        assert overall["measured"].sum() == 3 and overall["missing"].sum() == 4

    def test_invalid_breakdown_destination_keeps_previous_outputs(self):
        path = self.directory / "dataframe-2026050101.csv"
        path.write_text("Prompt Type,Model,long\nIteration,,1\n0,a,2\n")
        (self.directory / "hourly.csv").mkdir()
        previous = ["summary.csv", "plot-2026050101.jpg", "line_chart.jpg"]
        for name in previous:
            (self.directory / name).write_bytes(b"old")
        with self.assertRaises(IsADirectoryError):
            render(read_run(path), self.directory)
        for name in previous:
            self.assertEqual((self.directory / name).read_bytes(), b"old")
