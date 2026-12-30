"""Evaluate one-day-ahead bakery orders against a matched historical baseline."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from bakery_data import HISTORY_DAYS, HOLDOUT_START, ITEMS, TRAIN_END, SalesDay, simulate_sales
from forecast import holdout_predictions

UNDERAGE_COST = 3
OVERAGE_COST = 1


def asymmetric_cost(order: int, demand: int) -> int:
    """Charge more for a missed sale than for one leftover item."""
    return UNDERAGE_COST * max(0, demand - order) + OVERAGE_COST * max(0, order - demand)


def summarize(
    predictions: list[dict[str, float | int | str]],
) -> dict[str, dict[str, float | int]]:
    totals: dict[str, list[int]] = defaultdict(list)
    for row in predictions:
        demand = int(row["actual_demand"])
        totals["baseline"].append(asymmetric_cost(int(row["baseline_order"]), demand))
        totals["model"].append(asymmetric_cost(int(row["model_order"]), demand))

    count = len(predictions)
    return {
        method: {
            "weighted_cost": sum(costs),
            "cost_per_item_day": sum(costs) / count,
            "item_days": count,
            "underforecast_item_days": sum(
                int(row[f"{method}_order"]) < int(row["actual_demand"]) for row in predictions
            ),
            "overforecast_item_days": sum(
                int(row[f"{method}_order"]) > int(row["actual_demand"]) for row in predictions
            ),
        }
        for method, costs in (("baseline", totals["baseline"]), ("model", totals["model"]))
    }


def write_results(output_dir: Path = Path("results")) -> dict[str, Any]:
    """Run the frozen simulation and save all held-out decisions and metrics."""
    history: list[SalesDay] = simulate_sales()
    predictions = holdout_predictions(history)
    metrics: dict[str, Any] = {
        "data": "synthetic",
        "seed": 1630,
        "items": list(ITEMS),
        "history_days": HISTORY_DAYS,
        "training": {
            "last_day": TRAIN_END,
            "uncensored_item_days": sum(
                row.day >= 28 and row.day <= TRAIN_END and not row.stockout for row in history
            ),
        },
        "holdout": {
            "first_day": HOLDOUT_START,
            "last_day": HISTORY_DAYS - 1,
            "item_days": len(predictions),
            "stockout_item_days": sum(int(row["stockout"]) for row in predictions),
        },
        "order_policy": {
            "quantile": 0.75,
            "underage_cost_per_item": UNDERAGE_COST,
            "overage_cost_per_item": OVERAGE_COST,
        },
        "methods": summarize(predictions),
    }
    if metrics["methods"]["baseline"]["weighted_cost"] == 0:
        raise ValueError("The evaluation has no measurable baseline cost.")

    worst = max(
        predictions,
        key=lambda row: (
            asymmetric_cost(int(row["model_order"]), int(row["actual_demand"]))
            - asymmetric_cost(int(row["baseline_order"]), int(row["actual_demand"]))
        ),
    )
    metrics["visible_failure"] = {
        "day": int(worst["day"]),
        "item": str(worst["item"]),
        "actual_demand": int(worst["actual_demand"]),
        "observed_sales": int(worst["observed_sales"]),
        "baseline_order": int(worst["baseline_order"]),
        "model_order": int(worst["model_order"]),
        "baseline_cost": asymmetric_cost(int(worst["baseline_order"]), int(worst["actual_demand"])),
        "model_cost": asymmetric_cost(int(worst["model_order"]), int(worst["actual_demand"])),
        "stockout": bool(worst["stockout"]),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "holdout.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
