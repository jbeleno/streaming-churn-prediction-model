"""Figures computed on honest predictions, each one with its uncertainty."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from churn.arrays import FloatArray, IntArray

type Statistics = Callable[[FloatArray], FloatArray]

RESAMPLES = 1000


@dataclass(frozen=True)
class Interval:
    """A figure with its 95 % bootstrap interval."""

    value: float
    low: float
    high: float


class WeightedAuc:
    """Area under the ROC curve for any row weights, which makes the bootstrap cheap.

    Sorting happens once; each resample is one pass over the distinct scores.
    """

    def __init__(self, churned: IntArray, probability: FloatArray) -> None:
        self._churned = churned
        distinct, self._rank = np.unique(probability, return_inverse=True)
        self._size = len(distinct)

    def __call__(self, weights: FloatArray) -> float:
        positives = np.bincount(self._rank, weights * self._churned, self._size)
        negatives = np.bincount(self._rank, weights * (1 - self._churned), self._size)
        below = np.cumsum(negatives) - negatives
        wins = positives @ (below + negatives / 2)
        return float(wins / (positives.sum() * negatives.sum()))


def log_loss(churned: IntArray, probability: FloatArray) -> FloatArray:
    """Penalty per customer: grows without limit for a confident mistake."""
    safe = np.clip(probability, 1e-15, 1 - 1e-15)
    return np.asarray(-np.where(churned == 1, np.log(safe), np.log(1 - safe)))


def bootstrap(statistics: Statistics, rows: int, seed: int = 0) -> list[Interval]:
    """Recompute figures on resampled customers.

    ``statistics`` turns row weights into all the figures at once, so every one of them
    sees the same resamples and differences between models are paired.
    """
    random = np.random.default_rng(seed)
    draws = np.array(
        [
            statistics(np.bincount(random.integers(0, rows, rows), minlength=rows).astype(float))
            for _ in range(RESAMPLES)
        ]
    )
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    values = statistics(np.ones(rows))
    return [Interval(*map(float, figures)) for figures in zip(values, low, high, strict=True)]


@dataclass(frozen=True)
class CalibrationBin:
    predicted: float
    observed: float
    customers: int


def calibration(churned: IntArray, probability: FloatArray, bins: int = 10) -> list[CalibrationBin]:
    """Mean prediction against real churn, in groups with the same number of customers."""
    return [
        CalibrationBin(float(probability[rows].mean()), float(churned[rows].mean()), len(rows))
        for rows in np.array_split(np.argsort(probability, kind="stable"), bins)
    ]


def calibration_error(bins: list[CalibrationBin]) -> float:
    """Average distance between what was predicted and what happened."""
    total = sum(b.customers for b in bins)
    return sum(b.customers * abs(b.predicted - b.observed) for b in bins) / total
