"""Run the prototype: evaluate it by default, or rank one incoming shift's CSV."""

import argparse
import csv
import json
from pathlib import Path

from evaluate import SLOTS_PER_SHIFT, evaluate
from transfer_data import TRAIN_SHIFTS, read_transfers, simulate_shifts
from triage import fit_ranker, rank_model


def main() -> None:
    """Connect the CLI to evaluation or scoring and report invalid input to the user."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    evaluation = commands.add_parser("evaluate", help="Run the frozen synthetic holdout.")
    evaluation.add_argument("--output-dir", type=Path, default=Path("results"))
    ranking = commands.add_parser("rank", help="Score one shift's unlabeled CSV.")
    ranking.add_argument("csv_path", type=Path)
    ranking.add_argument("--slots", type=int, default=SLOTS_PER_SHIFT)
    args = parser.parse_args()

    if args.command != "rank":
        output_dir = args.output_dir if args.command == "evaluate" else Path("results")
        print(json.dumps(evaluate(output_dir), indent=2))
        return

    try:
        transfers = read_transfers(args.csv_path)
        if not 1 <= args.slots <= len(transfers):
            raise ValueError(
                f"--slots must be between 1 and the number of transfers ({len(transfers)})."
            )
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    # Match the evaluation's training cutoff, even for a new CSV with no labels.
    training = [case for case in simulate_shifts() if case.shift <= TRAIN_SHIFTS]
    ranked = rank_model(fit_ranker(training), transfers)
    print(json.dumps([row._asdict() for row in ranked[: args.slots]], indent=2))


# Running the script starts the CLI; importing it does not run an evaluation.
if __name__ == "__main__":
    main()
