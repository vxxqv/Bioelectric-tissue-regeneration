"""Exercise the small example through its documented command."""

import csv
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ExampleTest(unittest.TestCase):
    def test_small_run_writes_results_and_a_plot(self):
        with TemporaryDirectory() as work:
            output = Path(work)
            subprocess.run([sys.executable, str(ROOT / "Simulation.py"), "--n-base-trials", "12",
                            "--output-dir", str(output)], check=True, timeout=240)
            with (output / "results" / "trial_window_metrics.csv").open(newline="", encoding="utf-8") as source:
                rows = csv.DictReader(source)
                self.assertTrue(rows.fieldnames)
                self.assertIsNotNone(next(rows, None))
            with (output / "figures" / "figure1_model_overview.png").open("rb") as plot:
                self.assertEqual(plot.read(8), b"\x89PNG\r\n\x1a\n")
