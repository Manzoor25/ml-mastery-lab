# LinkedIn draft (not posted)

A bakery's production lead has to decide tonight how many pastries to bake tomorrow. I built a small Python prototype to compare a learned demand forecast with a simple recent-same-weekday rule.

On 510 held-out synthetic product-days across six fictional items, the model's weighted shortage-and-leftover cost was 5,705 versus 6,800 for the baseline, a 16.1% decrease under an assumed 3-to-1 cost ratio. It also made 307 overforecasts, compared with 240 for the baseline. And on one cinnamon-roll day, it ordered 45 when demand was 62; the baseline ordered 54.

This is a simulation, not evidence of bakery savings. I kept the misses in the results and used a later time period for evaluation. A real use would need reliable stockout-aware data and costs agreed with the people planning production.

[Prototype and raw results](https://github.com/Manzoor25/ml-mastery-lab/tree/main/projects/2026-12-30-bakery-demand-planning)
