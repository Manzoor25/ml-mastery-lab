"""Generate a reproducible synthetic bakery sales history."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SEED = 1630
HISTORY_DAYS = 365
TRAIN_END = 279
HOLDOUT_START = 280
ITEMS = (
    "sourdough",
    "baguette",
    "croissant",
    "blueberry_muffin",
    "cinnamon_roll",
    "oat_cookie",
)


@dataclass(frozen=True)
class SalesDay:
    day: int
    item: str
    weekday: int
    holiday: int
    promotion: int
    demand: int
    sales: int
    stockout: int


def simulate_sales() -> list[SalesDay]:
    """Create made-up daily demand, observed sales, and stockout labels."""
    rng = np.random.default_rng(SEED)
    rows: list[SalesDay] = []
    item_scale = dict(zip(ITEMS, (1.0, 0.8, 1.15, 0.9, 0.72, 1.25), strict=True))
    weekday_shape = np.array([0.88, 0.79, 0.82, 0.94, 1.17, 1.38, 1.23])

    for item_index, item in enumerate(ITEMS):
        scale = item_scale[item]
        for day in range(HISTORY_DAYS):
            weekday = day % 7
            holiday = int(day in {35, 88, 149, 212, 278, 341})
            promotion = int(rng.random() < 0.13)
            annual = 1.0 + 0.10 * np.sin(2 * np.pi * day / 365 + item_index * 0.3)
            drift = 1.0 + 0.00035 * day
            multiplier = 1.0 + 0.24 * holiday + 0.16 * promotion
            mean = 42 * scale * weekday_shape[weekday] * annual * drift * multiplier
            demand = max(0, int(rng.poisson(mean)))

            capacity = max(8, int(mean * rng.uniform(0.82, 1.55)))
            sales = min(demand, capacity)
            rows.append(
                SalesDay(
                    day=day,
                    item=item,
                    weekday=weekday,
                    holiday=holiday,
                    promotion=promotion,
                    demand=demand,
                    sales=sales,
                    stockout=int(sales < demand),
                )
            )
    return rows
