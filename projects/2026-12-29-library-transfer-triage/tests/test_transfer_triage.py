"""Exercise the same CLI commands a coordinator or evaluator would run."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the entry point from its own folder, even in repo-wide CI."""
    return subprocess.run(
        [sys.executable, "main.py", *args],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=False,
    )


class TransferTriageTests(unittest.TestCase):
    def test_evaluation_keeps_later_shifts_out_of_training_and_respects_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            result = run_cli("evaluate", "--output-dir", directory)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((Path(directory) / "metrics.json").read_text(encoding="utf-8"))
            with (Path(directory) / "holdout.csv").open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))

        shifts = {int(row["shift"]) for row in rows}
        self.assertLess(report["train"]["last_shift"], min(shifts))
        self.assertEqual(len(rows), report["holdout"]["cases"])
        self.assertEqual(len({row["transfer_id"] for row in rows}), len(rows))
        for method in ("model", "baseline"):
            selected = [row for row in rows if row[f"{method}_selected"] == "True"]
            self.assertEqual(
                Counter(int(row["shift"]) for row in selected),
                {shift: report["slots_per_shift"] for shift in shifts},
            )
            self.assertEqual(
                report[method]["flagged_late"],
                sum(row["late"] == "True" for row in selected),
            )
        self.assertTrue(report["example_missed_transfer"]["late"])
        self.assertFalse(report["example_missed_transfer"]["model_selected"])

    def test_rank_obeys_slot_budget_and_breaks_equal_scores_by_id(self) -> None:
        result = run_cli("rank", "example_shift.csv", "--slots", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = json.loads(result.stdout)
        self.assertEqual([row["transfer_id"] for row in rows], ["rush", "tie-a"])
        self.assertGreater(
            rows[0]["estimated_late_probability"], rows[1]["estimated_late_probability"]
        )

    def test_rank_explains_invalid_slot_count(self) -> None:
        result = run_cli("rank", "example_shift.csv", "--slots", "10")
        self.assertEqual(result.returncode, 2)
        self.assertIn("--slots must be between", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rank_rejects_outcome_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labeled.csv"
            path.write_text(
                "transfer_id,minutes_to_deadline,planned_route_minutes,queued_totes,hub_handoff,late\n"
                "case-1,80,30,2,0,0\n",
                encoding="utf-8",
            )
            result = run_cli("rank", str(path))
        self.assertEqual(result.returncode, 2)
        self.assertIn("CSV header must be:", result.stderr)

    def test_rank_rejects_duplicate_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicates.csv"
            path.write_text(
                "transfer_id,minutes_to_deadline,planned_route_minutes,queued_totes,hub_handoff\n"
                "same-id,80,30,2,0\n"
                "same-id,70,20,1,1\n",
                encoding="utf-8",
            )
            result = run_cli("rank", str(path), "--slots", "1")
        self.assertEqual(result.returncode, 2)
        self.assertIn("transfer ID must be nonempty and unique", result.stderr)


if __name__ == "__main__":
    unittest.main()
