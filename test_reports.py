import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import main
from reports import compile_dataframes, read_run, render, summarize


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


if __name__ == "__main__":
    unittest.main()
