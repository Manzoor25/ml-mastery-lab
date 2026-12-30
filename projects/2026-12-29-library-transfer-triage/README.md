# Library transfer triage

**Prototype using synthetic data.** A library transfer coordinator has five slots to prioritize each shift. The decision is which transfers to review for those slots before books miss their pickup windows. A late list is not enough: the coordinator needs an ordered shortlist and needs to know what it might miss.

## How it works

Slack is the time until the pickup deadline minus the planned drive time: the buffer for everything that could slow the transfer down. The baseline sorts by smallest slack. Logistic regression is a small model that estimates the chance of a yes/no event; here it combines slack, the sorting queue, and whether a transfer passes through a hub. Neither method sees actual arrival time before picking its five transfers.

```mermaid
flowchart TD
    A[Generate synthetic shifts] --> B[Earlier shifts: fit model]
    A --> C[Later shifts: get pre-decision inputs]
    B --> D[Order by estimated late risk]
    C --> D
    C --> E[Order by least slack]
    D --> F[Take five per shift for each method]
    E --> F
    F --> G[Compare picks with saved arrivals]
    G --> H[Save metrics and every held-out decision]
```

| File | Role |
| --- | --- |
| [main.py](main.py) | The entry point; dispatches to evaluation or reads and ranks one shift. |
| [transfer_data.py](transfer_data.py) | Defines pre-decision fields, reads a CSV, and simulates shifts. |
| [triage.py](triage.py) | Fits and scores the classifier and implements the least-slack baseline. |
| [evaluate.py](evaluate.py) | Splits by shift, compares both lists, and writes the results. |
| [tests/](tests/) | Exercises the same CLI as a reader or coordinator. |

## Setup and run

From this project folder, with Python 3.12 in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py rank example_shift.csv --slots 3
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The first command creates an isolated environment so these pins do not affect other projects. `main.py` regenerates [metrics.json](results/metrics.json) and [holdout.csv](results/holdout.csv). The `rank` command accepts one unlabeled shift with the header in [example_shift.csv](example_shift.csv); `hub_handoff` is `0` (no handoff) or `1` (handoff). The demonstration uses synthetic inputs and a model trained on synthetic labels. No keys or services are required.

## Held-out results

Fit once on 2,700 transfers from shifts 1-90. Evaluate on 900 transfers from shifts 91-120, of which 267 were late. The seed, model, features, split, and five-slot budget were fixed before the held-out run. Both methods selected 150 transfers in total.

| Method | Late among flags | False alarms | Late but not flagged | Precision@5 | Recall@5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Least slack (baseline) | 124 | 26 | 143 | 82.67% | 46.44% |
| Logistic regression | 129 | 21 | 138 | 86.00% | 48.31% |

Precision asks, "How many transfers on my shortlist were actually late?" Recall asks, "How many of all the late transfers did I find?" The model flagged five more late transfers at the same budget. It did not demonstrate five prevented misses: the simulator labels arrivals without a prioritization intervention.

**A miss:** `S091-T08` had 139 minutes until its deadline with 85 minutes planned for the drive. The model scored it at 24.49% and it did not make the shortlist. It actually took 142 minutes. The model had no observation of the realized delays, and other transfers scored higher in that shift. The raw CSV includes this miss and all the others.

## Limits and production use

- The generator makes queues and handoffs matter by construction and adds unobserved delay. Real operations may behave differently; scores are not calibrated probabilities for a working library.
- A limited list will miss late transfers. Keep a manual override and compare both methods in a shadow run using de-identified decision-time snapshots and actual arrivals. Check performance by route and shift, and measure whether prioritizing extra transfers actually improves arrival times before changing policy.
- This is a local batch CLI, not a dispatch integration. A production version needs agreed deadline and slot definitions, reliable arrival events, input monitoring, access controls for operational data, and a fallback to the manual rule.

The same setup can help a print shop queue jobs for human review or a fulfillment team choose which orders to check before a carrier cutoff. In both cases the comparison should use the same review budget.
