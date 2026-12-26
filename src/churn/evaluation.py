"""Compare every candidate on the same honest predictions and pick the one to serve."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from churn.arrays import FloatArray, IntArray
from churn.campaign import Campaign
from churn.candidates import Candidate
from churn.metrics import (
    CalibrationBin,
    Interval,
    WeightedAuc,
    bootstrap,
    calibration,
    calibration_error,
    log_loss,
)
from churn.segments import Segment, by_segment
from churn.validation import OutOfFold, out_of_fold

log = logging.getLogger(__name__)

# A choice, not a finding: below this difference the simpler model is served.
AUC_MARGIN = 0.002
OTHER_CHURN_RATES = (0.2, 0.05)


@dataclass(frozen=True)
class ModelResult:
    key: str
    label: str
    auc: Interval
    auc_gap: Interval
    log_loss: Interval
    calibration_error: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    profit_per_1000: Interval
    size_kb: float
    settings: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class RateScenario:
    """The same model in a business that loses customers at another rate."""

    churn_rate: float
    precision_corrected: float | None
    called_corrected: float
    profit_corrected: float
    profit_uncorrected: float


@dataclass(frozen=True)
class Evaluation:
    rows: int
    churn_rate: float
    campaign: Campaign
    call_everyone_per_1000: float
    models: tuple[ModelResult, ...]
    chosen: str
    calibration: list[CalibrationBin]
    segments: list[Segment]
    rate_scenarios: list[RateScenario]

    def model(self, key: str) -> ModelResult:
        return next(model for model in self.models if model.key == key)


def evaluate(
    candidates: tuple[Candidate, ...],
    table: pd.DataFrame,
    churned: pd.Series,
    campaign: Campaign,
) -> Evaluation:
    """Run the whole comparison. ``candidates`` go from simplest to most complex."""
    predictions: list[OutOfFold] = []
    for candidate in candidates:
        predictions.append(out_of_fold(candidate, table, churned))
        log.info("%s: %.0f s de validación anidada", candidate.key, predictions[-1].seconds)

    outcomes = churned.to_numpy(dtype=np.int64)
    models = _measure_all(predictions, outcomes, campaign)
    chosen = simplest_within_margin(models)
    probability = predictions[[model.key for model in models].index(chosen)].probability
    return Evaluation(
        rows=len(outcomes),
        churn_rate=float(outcomes.mean()),
        campaign=campaign,
        call_everyone_per_1000=1000
        * float(campaign.expected_profit(outcomes.astype(float)).mean()),
        models=models,
        chosen=chosen,
        calibration=calibration(outcomes, probability),
        segments=by_segment(table, outcomes, probability),
        rate_scenarios=[
            rate_scenario(rate, probability, outcomes, campaign) for rate in OTHER_CHURN_RATES
        ],
    )


def simplest_within_margin(models: tuple[ModelResult, ...]) -> str:
    best = max(model.auc.value for model in models)
    return next(model.key for model in models if model.auc.value >= best - AUC_MARGIN)


def rate_scenario(
    rate: float,
    probability: FloatArray,
    outcomes: IntArray,
    campaign: Campaign,
) -> RateScenario:
    """Reweight leavers and stayers so that ``rate`` of the customers leave."""
    observed = float(outcomes.mean())
    weights = np.where(outcomes == 1, rate / observed, (1 - rate) / (1 - observed))
    shift = np.log(rate / (1 - rate)) - np.log(observed / (1 - observed))
    corrected = 1 / (1 + (1 - probability) / np.maximum(probability, 1e-15) * np.exp(-shift))
    called = corrected > campaign.threshold
    precision = np.average(outcomes[called], weights=weights[called]) if called.any() else None
    return RateScenario(
        churn_rate=rate,
        precision_corrected=None if precision is None else float(precision),
        called_corrected=float(np.average(called, weights=weights)),
        profit_corrected=_per_1000(campaign.realised_profit(corrected, outcomes), weights),
        profit_uncorrected=_per_1000(campaign.realised_profit(probability, outcomes), weights),
    )


def _measure_all(
    predictions: list[OutOfFold], outcomes: IntArray, campaign: Campaign
) -> tuple[ModelResult, ...]:
    areas = [WeightedAuc(outcomes, found.probability) for found in predictions]
    losses = np.array([log_loss(outcomes, found.probability) for found in predictions])
    profits = np.array(
        [1000 * campaign.realised_profit(found.probability, outcomes) for found in predictions]
    )
    everyone = np.ones(len(outcomes))
    best = int(np.argmax([area(everyone) for area in areas]))

    def figures(weights: FloatArray) -> FloatArray:
        auc = np.array([area(weights) for area in areas])
        total = weights.sum()
        return np.concatenate(
            [auc, auc - auc[best], losses @ weights / total, profits @ weights / total]
        )

    intervals = bootstrap(figures, len(outcomes))
    return tuple(
        _measure(found, outcomes, intervals[position :: len(predictions)])
        for position, found in enumerate(predictions)
    )


def _measure(found: OutOfFold, outcomes: IntArray, intervals: list[Interval]) -> ModelResult:
    auc, auc_gap, loss, profit = intervals
    flagged = found.probability >= 0.5
    hits = int((flagged & (outcomes == 1)).sum())
    precision = hits / max(int(flagged.sum()), 1)
    recall = hits / int(outcomes.sum())
    return ModelResult(
        key=found.candidate.key,
        label=found.candidate.label,
        auc=auc,
        auc_gap=auc_gap,
        log_loss=loss,
        profit_per_1000=profit,
        calibration_error=calibration_error(calibration(outcomes, found.probability)),
        accuracy=float((flagged == outcomes).mean()),
        precision=precision,
        recall=recall,
        f1=2 * precision * recall / max(precision + recall, 1e-15),
        size_kb=found.size_kb,
        settings=found.settings,
    )


def _per_1000(profit: FloatArray, weights: FloatArray) -> float:
    return 1000 * float(np.average(profit, weights=weights))
