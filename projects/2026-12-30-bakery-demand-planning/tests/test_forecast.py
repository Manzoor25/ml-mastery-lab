from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from bakery_data import HISTORY_DAYS, HOLDOUT_START, ITEMS, TRAIN_END, simulate_sales
from evaluate import asymmetric_cost, write_results
from forecast import baseline_forecast, feature_vector, holdout_predictions


class BakeryForecastTests(unittest.TestCase):
    def test_synthetic_history_is_reproducible_and_has_stockout_labels(self) -> None:
        first = simulate_sales()
        second = simulate_sales()
        self.assertEqual(first, second)
        self.assertEqual(len(first), HISTORY_DAYS * len(ITEMS))
        self.assertTrue(any(row.stockout for row in first))

    def test_features_ignore_target_outcomes_and_baseline_has_history(self) -> None:
        history = simulate_sales()
        features = feature_vector(history, ITEMS[0], HOLDOUT_START)
        self.assertEqual(len(features), 10)
        target_index = next(
            index
            for index, row in enumerate(history)
            if row.item == ITEMS[0] and row.day == HOLDOUT_START
        )
        history[target_index] = replace(history[target_index], demand=999, sales=999)
        self.assertEqual(features, feature_vector(history, ITEMS[0], HOLDOUT_START))
        self.assertGreaterEqual(baseline_forecast(history, ITEMS[0], HOLDOUT_START), 0)

    def test_underforecast_cost_is_weighted_more_than_overforecast(self) -> None:
        self.assertEqual(asymmetric_cost(8, 10), 6)
        self.assertEqual(asymmetric_cost(12, 10), 2)

    def test_holdout_is_later_than_training_and_saves_raw_predictions(self) -> None:
        self.assertGreater(HOLDOUT_START, TRAIN_END)
        predictions = holdout_predictions(simulate_sales())
        self.assertEqual(len(predictions), (HISTORY_DAYS - HOLDOUT_START) * len(ITEMS))
        self.assertTrue(all(int(row["day"]) >= HOLDOUT_START for row in predictions))
        self.assertEqual(predictions[0]["item"], ITEMS[0])

    def test_evaluation_writes_metrics_and_every_holdout_decision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            metrics = write_results(Path(directory))
            self.assertEqual(metrics["holdout"]["item_days"], 85 * len(ITEMS))
            self.assertTrue((Path(directory) / "metrics.json").is_file())
            self.assertEqual(
                len((Path(directory) / "holdout.csv").read_text(encoding="utf-8").splitlines()),
                metrics["holdout"]["item_days"] + 1,
            )
            self.assertGreaterEqual(
                metrics["visible_failure"]["model_cost"],
                metrics["visible_failure"]["baseline_cost"],
            )


if __name__ == "__main__":
    unittest.main()
