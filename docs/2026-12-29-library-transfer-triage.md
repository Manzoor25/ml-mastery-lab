---
layout: default
title: Library transfer triage
---

[Back to the portfolio](./index.html)

# Which library transfers should go first?

A library coordinator has more transfers than available courier slots. If a book arrives after its pickup deadline, a reader may have to wait or make another trip. Which transfers should the coordinator check first?

One rule is to prioritize whichever transfer has the least time left after subtracting the planned drive. That is easy to explain, but two transfers with the same time left can have different risks if one has a longer sorting queue or another handoff. The prototype includes those details when ordering the list.

## What happened in the simulation

On 900 made-up transfers from later shifts, 267 would have arrived late without intervention. Both approaches flagged 150 transfers. The prototype flagged **129** of the late ones, compared with **124** for the time-left rule. It still missed **138**.

In one miss, a transfer had 139 minutes to get there and a planned drive of 85 minutes. The actual arrival took 142 minutes, and neither approach flagged it. That is why the list is a starting point for a coordinator, not a guarantee.

This was a synthetic experiment. It does not show that a real courier trip was saved or a real reader got a book earlier. A library would need to test the ranking on its own arrival records before using it to change routes.

[Prototype and setup](https://github.com/Manzoor25/ml-mastery-lab/tree/main/projects/2026-12-29-library-transfer-triage) | [Saved evaluation](https://github.com/Manzoor25/ml-mastery-lab/blob/main/projects/2026-12-29-library-transfer-triage/results/metrics.json)
