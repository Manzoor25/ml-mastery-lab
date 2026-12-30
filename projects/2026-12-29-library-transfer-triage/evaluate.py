"""Compare both rankers on later synthetic shifts and preserve every decision."""

import csv
import json
from collections.abc import Sequence
from itertools import groupby
from pathlib import Path
from typing import NamedTuple, TypedDict

from transfer_data import SEED, TRAIN_SHIFTS, Outcome, simulate_shifts
from triage import fit_ranker, rank_baseline, rank_model

SLOTS_PER_SHIFT = 5


class Decision(NamedTuple):
    shift: int
    transfer_id: str
    minutes_to_deadline: int
    planned_route_minutes: int
    queued_totes: int
    hub_handoff: int
    actual_minutes: int
    late: bool
    model_probability: float
    model_selected: bool
    baseline_selected: bool


class SelectionMetrics(TypedDict):
    flagged: int
    flagged_late: int
    false_alarms: int
    missed_late: int
    precision_at_5: float
    recall_at_5: float


def score(holdout: Sequence[Outcome], training: Sequence[Outcome]) -> list[Decision]:
    """Fit once on earlier shifts, then give both rankers the same budget on each later shift."""
    model = fit_ranker(training)
    decisions: list[Decision] = []
    for shift, group in groupby(holdout, key=lambda case: case.shift):
        shift_cases = list(group)
        transfers = [case.transfer for case in shift_cases]
        ranked_model = rank_model(model, transfers)
        model_flags = {row.transfer_id for row in ranked_model[:SLOTS_PER_SHIFT]}
        baseline_flags = set(rank_baseline(transfers)[:SLOTS_PER_SHIFT])
        model_probabilities = dict(ranked_model)
        for case in shift_cases:
            transfer_id = case.transfer.transfer_id
            decisions.append(
                Decision(
                    shift,
                    *case.transfer,
                    case.actual_minutes,
                    case.late(),
                    model_probabilities[transfer_id],
                    transfer_id in model_flags,
                    transfer_id in baseline_flags,
                )
            )
    return decisions


def metrics(decisions: Sequence[Decision], selected: Sequence[Decision]) -> SelectionMetrics:
    """Measure how many flags were useful and how many late transfers were missed."""
    flagged_late = sum(row.late for row in selected)
    total_late = sum(row.late for row in decisions)
    return {
        "flagged": len(selected),
        "flagged_late": flagged_late,
        "false_alarms": len(selected) - flagged_late,
        "missed_late": total_late - flagged_late,
        "precision_at_5": flagged_late / len(selected),
        "recall_at_5": flagged_late / total_late,
    }


def evaluate(output_dir: Path) -> dict[str, object]:
    """Save one metrics summary and an auditable CSV of the frozen holdout."""
    outcomes = simulate_shifts()
    training = [case for case in outcomes if case.shift <= TRAIN_SHIFTS]
    holdout = [case for case in outcomes if case.shift > TRAIN_SHIFTS]
    decisions = score(holdout, training)
    first_miss = next((row for row in decisions if row.late and not row.model_selected), None)
    report: dict[str, object] = {
        "data": "synthetic",
        "seed": SEED,
        "slots_per_shift": SLOTS_PER_SHIFT,
        "train": {
            "first_shift": training[0].shift,
            "last_shift": training[-1].shift,
            "cases": len(training),
        },
        "holdout": {
            "first_shift": holdout[0].shift,
            "last_shift": holdout[-1].shift,
            "cases": len(holdout),
            "late": sum(row.late for row in decisions),
        },
        "baseline": metrics(decisions, [row for row in decisions if row.baseline_selected]),
        "model": metrics(decisions, [row for row in decisions if row.model_selected]),
        "example_missed_transfer": first_miss._asdict() if first_miss is not None else None,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        f"{json.dumps(report, indent=2)}\n", encoding="utf-8", newline="\n"
    )
    with (output_dir / "holdout.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(Decision._fields)
        writer.writerows(decisions)
    return report
