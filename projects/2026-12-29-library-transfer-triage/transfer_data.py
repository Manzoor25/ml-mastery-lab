"""Define the transfer rows used by both the simulation and the scoring CLI."""

import csv
from pathlib import Path
from random import Random
from typing import NamedTuple

SEED = 307
TRAIN_SHIFTS = 90
TOTAL_SHIFTS = 120
TRANSFERS_PER_SHIFT = 30


# Only fields a coordinator knows before allocating a courier slot belong here.
class Transfer(NamedTuple):
    transfer_id: str
    minutes_to_deadline: int
    planned_route_minutes: int
    queued_totes: int
    hub_handoff: int

    def slack_minutes(self) -> int:
        """Return the minutes left for delays after the planned drive."""
        return self.minutes_to_deadline - self.planned_route_minutes


# Keep the observed outcome outside Transfer so the ranker never receives it.
class Outcome(NamedTuple):
    shift: int
    transfer: Transfer
    actual_minutes: int

    def late(self) -> bool:
        """Count a transfer as late only after its deadline has passed."""
        return self.actual_minutes > self.transfer.minutes_to_deadline


def simulate_shifts() -> list[Outcome]:
    """Generate chronologically ordered synthetic transfers and their outcomes."""
    rng = Random(SEED)
    outcomes: list[Outcome] = []
    for shift in range(1, TOTAL_SHIFTS + 1):
        # A shift-wide traffic delay and occasional disruptions are unobserved at scoring time.
        traffic_delay = rng.gauss(0, 11)
        for case_number in range(1, TRANSFERS_PER_SHIFT + 1):
            route = rng.randint(30, 120)
            slack = rng.randint(-12, 150)
            queue = rng.randint(0, 12)
            handoff = int(rng.random() < 0.35)
            transfer = Transfer(
                f"S{shift:03d}-T{case_number:02d}", route + slack, route, queue, handoff
            )
            disruption = rng.randint(25, 85) if rng.random() < 0.09 else 0
            actual = route + 5 + 3 * queue + 19 * handoff + traffic_delay + rng.gauss(0, 17)
            outcomes.append(Outcome(shift, transfer, max(1, round(actual + disruption))))
    return outcomes


def read_transfers(path: Path) -> list[Transfer]:
    """Read one shift's unlabeled CSV and reject malformed or duplicate rows."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, []) != list(Transfer._fields):
            raise ValueError(f"CSV header must be: {','.join(Transfer._fields)}")

        transfers: list[Transfer] = []
        seen_ids: set[str] = set()
        for line, row in enumerate(reader, start=2):
            try:
                transfer_id, deadline, route, queue, handoff = row
                transfer = Transfer(
                    transfer_id.strip(), int(deadline), int(route), int(queue), int(handoff)
                )
            except ValueError as error:
                raise ValueError(
                    f"CSV line {line}: expected an ID and four integer fields."
                ) from error
            if not transfer.transfer_id or transfer.transfer_id in seen_ids:
                raise ValueError(f"CSV line {line}: transfer ID must be nonempty and unique.")
            if not (
                transfer.minutes_to_deadline > 0
                and transfer.planned_route_minutes > 0
                and transfer.queued_totes >= 0
                and transfer.hub_handoff in (0, 1)
            ):
                raise ValueError(
                    f"CSV line {line}: use positive minutes, nonnegative queue, and 0/1 handoff."
                )
            seen_ids.add(transfer.transfer_id)
            transfers.append(transfer)
    if not transfers:
        raise ValueError("CSV must contain at least one transfer.")
    return transfers
