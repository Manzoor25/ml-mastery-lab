"""Fit a late-risk model and order a shift's transfers without looking at outcomes."""

from collections.abc import Sequence
from typing import NamedTuple

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from transfer_data import Outcome, Transfer


class RankedTransfer(NamedTuple):
    transfer_id: str
    estimated_late_probability: float


def features(transfer: Transfer) -> tuple[int, int, int]:
    """Give the model the same three pre-decision inputs at training and scoring."""
    return transfer.slack_minutes(), transfer.queued_totes, transfer.hub_handoff


def fit_ranker(training_cases: Sequence[Outcome]) -> Pipeline:
    """Fit a simple classifier that estimates lateness instead of only ranking on slack."""
    # A pipeline fits scaling on the training rows only, so the holdout cannot set its parameters.
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(
        [features(case.transfer) for case in training_cases],
        [case.late() for case in training_cases],
    )
    return model


def rank_model(model: Pipeline, transfers: Sequence[Transfer]) -> list[RankedTransfer]:
    """Order a shift by estimated late risk; break ties by transfer ID."""
    probabilities = model.predict_proba([features(transfer) for transfer in transfers])[:, 1]
    ranked = [
        RankedTransfer(transfer.transfer_id, float(probability))
        for transfer, probability in zip(transfers, probabilities, strict=True)
    ]
    return sorted(ranked, key=lambda row: (-row.estimated_late_probability, row.transfer_id))


def rank_baseline(transfers: Sequence[Transfer]) -> list[str]:
    """Order a shift by least available slack, a rule that needs no training."""
    return [
        transfer.transfer_id
        for transfer in sorted(transfers, key=lambda row: (row.slack_minutes(), row.transfer_id))
    ]
