---
layout: default
title: Bakery demand planning
---

[Back to the portfolio](./index.html)

# How much should a bakery prepare for tomorrow?

A neighborhood bakery's production lead has to choose quantities before customers arrive. Bake too little and some customers may not find what they want; bake too much and food may be left over. This local prototype compares a small forecasting model with a simple rule based on recent matching weekdays.

## What happened in the simulation

I generated a year of fictional sales and demand for six bakery items, then held out the last 85 days. For each of 510 item-days, both approaches chose an order at the same target: the 75th percentile. The evaluation charged three units of cost for each unmet item and one for each leftover item.

The simple rule's total weighted cost was **6,800**. The model's was **5,705**, or **16.1% lower** in this simulation. That is not money saved by a real bakery; it is a comparison under assumptions in generated data. The model also ordered above actual demand on 307 item-days, versus 240 for the rule.

One result went the other way: on day 341, simulated cinnamon-roll demand was 62. The model ordered 45, while the baseline ordered 54. Under the assumed costs, that day's model cost was 51 compared with 24 for the baseline. The project keeps this miss alongside the rest of the decisions.

## Before anyone used this

The synthetic demand patterns and shortage-to-leftover ratio are assumptions. Actual sales can hide demand when shelves are empty, and real costs vary by item and day. A bakery would need trustworthy stockout-aware records, agreement on costs, a future-date comparison against its own current process, and a human override. This experiment does not control inventory or production.

[Prototype and instructions](https://github.com/Manzoor25/ml-mastery-lab/tree/main/projects/2026-12-30-bakery-demand-planning) | [Saved evaluation](https://github.com/Manzoor25/ml-mastery-lab/blob/main/projects/2026-12-30-bakery-demand-planning/results/metrics.json)
