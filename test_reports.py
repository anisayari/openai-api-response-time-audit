import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Event
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import main
from reports import compile_dataframes, hourly_short_means, read_run, render, summarize


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.latest = self.directory / "dataframe-2026020100.csv"
        self.latest.write_text(
            "Prompt Type,Model,long,medium,short,short,short\n"
            "Iteration,,1,1,1,2,3\n"
            "0,example,9,,1,2,3\n1,other,,2,,,\n"
        )

    def test_all_repetitions_contribute_to_percentiles_without_header_rows(self):
        run = read_run(self.latest)
        self.assertEqual(len(run), 10)
        stats = summarize(run).set_index(["Model", "Prompt Type"])
        row = stats.loc[("example", "short")]
        self.assertEqual(row.measured, 3)
        self.assertEqual(row.mean_s, 2)
        self.assertEqual(row.median_s, 2)
        self.assertAlmostEqual(row.p95_s, 2.9)
        self.assertEqual(stats.loc[("other", "short")].missing, 3)

    def test_history_is_sorted_and_can_mix_iteration_counts(self):
        (self.directory / "dataframe-2026013123.csv").write_text(
            "Prompt Type,Model,short\nIteration,,1\n0,example,0\n"
        )
        history = compile_dataframes(self.directory)
        self.assertEqual(history["Datetime"].nunique(), 2)
        self.assertEqual(history.iloc[0].Duration, 0)
        self.assertEqual(history.iloc[0].Datetime.hour, 23)
        self.assertEqual(history["Duration"].count(), 6)

    def test_malformed_headers_and_samples_are_reported_with_filename(self):
        original = self.latest.read_text()
        for case in [
            "",
            original.replace("1,2,3\n0", "1,2,2\n0"),
            original.replace("9,,", "NaN,,"),
            original.replace("9,,", "-2,,"),
            original.replace("9,,", "extra,9,,"),
            original.replace("other", "example"),
        ]:
            with self.subTest(case=case):
                self.latest.write_text(case)
                with self.assertRaisesRegex(ValueError, self.latest.name):
                    read_run(self.latest)

    def test_empty_directory_has_actionable_error(self):
        self.latest.unlink()
        with self.assertRaisesRegex(ValueError, "No hourly"):
            compile_dataframes(self.directory)

    def test_render_without_short_measurements(self):
        self.latest.write_text("Prompt Type,Model,long\nIteration,,1\n0,example,12\n")
        render(read_run(self.latest), self.directory)
        with Image.open(self.directory / "line_chart.jpg") as figure:
            figure.verify()

    def test_offline_cli_produces_both_figures_and_summary_without_touching_inputs(
        self,
    ):
        original = self.latest.read_bytes()
        destination = self.directory / "reports"
        with patch.object(
            main, "main", side_effect=AssertionError("unexpected live audit")
        ):
            main.run(
                [
                    "--offline",
                    "--results",
                    str(self.directory),
                    "--output",
                    str(destination),
                ]
            )
        for name in ("plot-2026020100.jpg", "line_chart.jpg"):
            with Image.open(destination / name) as figure:
                self.assertEqual(figure.format, "JPEG")
                figure.verify()
        with (destination / "summary.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 6)
        self.assertEqual(self.latest.read_bytes(), original)

    def test_collecting_preserves_entirely_failed_models_and_iterations(self):
        with (
            patch.object(main, "models", ["a", "b"]),
            patch.object(main, "iterations", 2),
            patch.object(
                main,
                "test_model_speed",
                side_effect=lambda model, *_: 1 if model == "a" else None,
            ),
        ):
            frame = main.main()
        frame.to_csv(self.latest)
        run = read_run(self.latest)
        self.assertEqual(len(run), 12)
        self.assertEqual(run["Duration"].isna().sum(), 6)

    def test_failed_collection_never_replaces_a_previous_export(self):
        with patch.object(main, "test_model_speed", return_value=None):
            with self.assertRaisesRegex(ValueError, "No API requests succeeded"):
                main.main()


    def test_existing_hour_skips_the_entire_paid_path(self):
        before = self.latest.read_bytes()
        with (
            patch.dict("os.environ", {"OPENAI_API_KEY": "synthetic"}),
            patch.object(main, "datetime") as clock,
            patch.object(main, "test_model_speed", side_effect=AssertionError("unexpected live request")) as calls,
        ):
            clock.now.return_value = datetime(2026, 2, 1)
            main.run(["--results", str(self.directory)])
        calls.assert_not_called()
        self.assertEqual(self.latest.read_bytes(), before)
        self.assertTrue((self.directory / "summary.csv").exists())

    def test_concurrent_collection_calls_the_collector_once(self):
        ready, release = Event(), Event()
        stamp = "2026020101"

        def fake_collection():
            ready.set()
            if not release.wait(5):
                raise TimeoutError("test synchronization failed")
            with patch.object(main, "test_model_speed", return_value=0.25):
                return real_collector()

        real_collector = main.main
        with (
            patch.object(main, "main", side_effect=fake_collection) as calls,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            pending = pool.submit(main.collect_hour, self.directory, stamp)
            try:
                self.assertTrue(ready.wait(5))
                self.assertEqual(compile_dataframes(self.directory)["Datetime"].nunique(), 1)
                with self.assertRaisesRegex(ValueError, "already in progress"):
                    main.collect_hour(self.directory, stamp)
            finally:
                release.set()
            self.assertTrue(pending.result())
            self.assertFalse(main.collect_hour(self.directory, stamp))
            calls.assert_called_once()
        run = read_run(self.directory / ("dataframe-" + stamp + ".csv"))
        self.assertEqual(len(run), 24)
        self.assertTrue((run["Duration"] == 0.25).all())
        self.assertEqual(list(self.directory.glob("*.pending")), [])

    def test_partial_hourly_write_is_not_published_or_left_locked(self):
        def fail(stream):
            stream.write("partial")
            raise OSError("full disk")

        with patch.object(main, "main") as collector:
            collector.return_value.to_csv.side_effect = fail
            with self.assertRaisesRegex(OSError, "full disk"):
                main.collect_hour(self.directory, "2026020101")
        self.assertEqual(list(self.directory.iterdir()), [self.latest])
        with patch.object(main, "test_model_speed", return_value=0.5):
            self.assertTrue(main.collect_hour(self.directory, "2026020101"))

    def test_failed_summary_keeps_both_previous_plots_and_csv(self):
        reports = ["plot-2026020100.jpg", "line_chart.jpg", "summary.csv"]
        for name in reports:
            (self.directory / name).write_bytes(b"previous")
        with (
            patch.object(main.pd.DataFrame, "to_csv", side_effect=OSError("write failed")),
            self.assertRaisesRegex(OSError, "write failed"),
        ):
            render(read_run(self.latest), self.directory)
        for name in reports:
            self.assertEqual((self.directory / name).read_bytes(), b"previous")
        self.assertEqual(list(self.directory.glob(".audit-*")), [])

    def test_missing_hours_break_lines_without_materializing_the_entire_gap(self):
        (self.directory / "dataframe-2020060100.csv").write_bytes(self.latest.read_bytes())
        trend = hourly_short_means(compile_dataframes(self.directory))
        self.assertEqual(len(trend), 3)
        self.assertTrue(trend.iloc[1].isna().all())
        self.assertEqual(trend.iloc[2]["example"], 2)

    def test_whitespace_cannot_duplicate_a_model(self):
        self.latest.write_text(self.latest.read_text().replace("other", "   example  "))
        with self.assertRaisesRegex(ValueError, "duplicate model"):
            read_run(self.latest)


if __name__ == "__main__":
    unittest.main()
