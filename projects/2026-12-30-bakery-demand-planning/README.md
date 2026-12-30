# Bakery demand planning

**Local prototype with synthetic data.** A small bakery's production lead has to set tomorrow's bake quantities without knowing tomorrow's demand. Too few items mean missed sales; too many mean leftovers. This experiment compares a learned forecast with a straightforward recent-same-weekday rule.

## How it works

The simulation makes one year of daily demand for six fictional bakery items. Weekday patterns, a mild trend, seasonal variation, planned promotions, holidays, random demand, and occasional capacity-limited sales are included. Stockout days are labeled and excluded from training and the baseline's historical samples. The model forecasts a demand quantile from calendar information and completed sales; both methods use the same 75th-percentile order target. Under the stated costs, one unit of unmet demand costs three times one leftover unit.

```mermaid
flowchart TD
    A[Generate synthetic daily demand and sales] --> B[Days 0-279: fit per-item quantile models]
    A --> C[Days 280-364: one-day-ahead holdout]
    B --> D[Forecast 75th percentile from calendar and sales lags]
    C --> D
    C --> E[Baseline: recent matching weekdays]
    D --> F[Compare orders with simulated demand]
    E --> F
    F --> G[Save every decision and weighted cost]
```

The split is chronological. The models are fitted once using uncensored data through day 279. Holdout forecasts start on day 280; for each day, previous completed sales are available, as in a one-day-ahead planning decision. No held-out score is used to tune the model.

## Setup and run

Requires Python 3.12. From this folder, create a fresh environment and run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py
```

The dependency versions are pinned. The run writes [metrics.json](results/metrics.json) and one row per held-out item-day to [holdout.csv](results/holdout.csv). All inputs are generated locally; no external data, paid APIs, or cloud services are used.

## Held-out results

The holdout contains 510 item-days: six items over 85 later days, including 132 simulated stockout days. Using the fixed 3:1 cost ratio, the same-weekday baseline had a total weighted cost of **6,800** (13.33 per item-day). The quantile model had a cost of **5,705** (11.19 per item-day), **16.1% lower**. The baseline underforecast 247 item-days and overforecast 240; the model underforecast 180 and overforecast 307. These are simulation outcomes, not bakery sales or savings.

**A visible failure:** On simulated day 341, cinnamon-roll demand was 62. The baseline ordered 54 and the model ordered 45, so their weighted costs were 24 and 51, respectively. A per-item day can still be substantially worse even when the aggregate is better; the full held-out file keeps every miss visible.

## Limitations and production needs

- The generator's demand patterns and cost ratio are assumptions, not facts about a bakery. The apparent improvement is valid only for this synthetic setup.
- Real sales may be censored by stockouts, and promotions, holidays, waste, and substitutions may be recorded inconsistently. A real evaluation needs trustworthy order-time data and an explicit estimate of lost demand.
- Before use, a bakery would need to select costs with its operators, compare against its current process over future dates, review performance by product and season, and keep a human override. This prototype does not connect to inventory or make production decisions.

The same approach could help a florist plan perishable stems or a small café set daily pastry quantities, provided their demand history and costs are measured locally.
