"""Train quantile forecasts and a same-weekday historical baseline."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from bakery_data import HOLDOUT_START, ITEMS, TRAIN_END, SalesDay
from sklearn.ensemble import GradientBoostingRegressor

QUANTILE = 0.75
LAGS = (7, 14, 28)


def feature_vector(history: Sequence[SalesDay], item: str, day: int) -> list[float]:
    """Build decision-time features from calendar context and completed sales."""
    item_rows = {row.day: row for row in history if row.item == item}
    if any(day - lag not in item_rows for lag in LAGS):
        raise ValueError(f"History is missing a required lag for {item} on day {day}.")
    current_weekday = day % 7
    return [
        float(day),
        float(current_weekday),
        float(np.sin(2 * np.pi * day / 365)),
        float(np.cos(2 * np.pi * day / 365)),
        float(day in {35, 88, 149, 212, 278, 341}),
        float(item_rows[day].promotion),
        float(item_rows[day - 7].sales),
        float(item_rows[day - 14].sales),
        float(item_rows[day - 28].sales),
        float(np.mean([item_rows[day - lag].sales for lag in (7, 14, 21, 28)])),
    ]


def fit_models(history: Sequence[SalesDay]) -> dict[str, GradientBoostingRegressor]:
    """Fit one 75th-percentile model per item using uncensored training days."""
    models: dict[str, GradientBoostingRegressor] = {}
    for item in ITEMS:
        rows = [row for row in history if row.item == item and row.day <= TRAIN_END]
        usable = [row for row in rows if row.day >= 28 and not row.stockout]
        if len(usable) < 100:
            raise ValueError(f"Not enough uncensored training days for {item}.")
        model = GradientBoostingRegressor(
            loss="quantile",
            alpha=QUANTILE,
            n_estimators=100,
            learning_rate=0.04,
            max_depth=2,
            random_state=1630,
        )
        model.fit(
            [feature_vector(history, item, row.day) for row in usable],
            [row.demand for row in usable],
        )
        models[item] = model
    return models


def baseline_forecast(history: Sequence[SalesDay], item: str, day: int) -> float:
    """Estimate a 75th percentile from up to eight recent matching weekdays."""
    item_rows = {row.day: row for row in history if row.item == item}
    samples = [
        item_rows[past_day].sales
        for past_day in range(day - 7, max(-1, day - 57), -7)
        if past_day in item_rows and not item_rows[past_day].stockout
    ]
    if not samples:
        raise ValueError(f"No uncensored weekday history for {item} on day {day}.")
    return float(np.quantile(samples, QUANTILE))


def holdout_predictions(history: Sequence[SalesDay]) -> list[dict[str, float | int | str]]:
    """Forecast each item-day after the fixed training cutoff."""
    models = fit_models(history)
    row_index = {(row.item, row.day): row for row in history}
    predictions: list[dict[str, float | int | str]] = []
    for day in range(HOLDOUT_START, max(row.day for row in history) + 1):
        for item in ITEMS:
            actual = row_index[(item, day)]
            baseline = baseline_forecast(history, item, day)
            model = float(models[item].predict([feature_vector(history, item, day)])[0])
            predictions.append(
                {
                    "day": day,
                    "item": item,
                    "actual_demand": actual.demand,
                    "observed_sales": actual.sales,
                    "stockout": actual.stockout,
                    "baseline_order": max(0, int(np.ceil(baseline))),
                    "model_order": max(0, int(np.ceil(model))),
                }
            )
    return predictions
