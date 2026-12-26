"""scikit-learn estimators written for this problem: the scorecard and the rule to beat."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from churn.arrays import FloatArray, IntArray
from churn.binning import learn_bins
from churn.bins import Bins
from churn.scorecard import Scorecard, Variable


class _ProbabilityClassifier(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """Turns a churn probability into the two-column answer scikit-learn expects."""

    def _churn_probability(self, table: pd.DataFrame) -> FloatArray:
        raise NotImplementedError

    def predict_proba(self, table: pd.DataFrame) -> FloatArray:
        churn = self._churn_probability(table)
        return np.column_stack([1 - churn, churn])

    def predict(self, table: pd.DataFrame) -> IntArray:
        return (self._churn_probability(table) >= 0.5).astype(np.int64)


class ScorecardClassifier(_ProbabilityClassifier):
    """Learn the groups of every variable, then one weight per group.

    ``min_gain`` is how much a cut must reduce the impurity to be kept: raising it
    drops the variables that say nothing about churn.
    """

    def __init__(self, min_gain: float = 1e-4) -> None:
        self.min_gain = min_gain

    def fit(self, table: pd.DataFrame, churned: pd.Series) -> Self:
        bins = {
            str(column): found
            for column in table.columns
            if (found := learn_bins(table[column], churned, self.min_gain)) is not None
        }
        if not bins:
            raise ValueError("no variable separates churn; lower min_gain or add data")
        blocks = {name: _indicators(found, table[name]) for name, found in bins.items()}
        model = LogisticRegression(alpha=1.0, max_iter=1000).fit(
            np.hstack(list(blocks.values())), churned
        )

        intercept = float(model.intercept_[0])
        variables = []
        start = 0
        for name, found in bins.items():
            weights = model.coef_[0][start : start + found.count]
            start += found.count
            # Centring makes every weight a difference against the average customer.
            average = float(blocks[name].mean(axis=0) @ weights)
            intercept += average
            variables.append(
                Variable(name, found, tuple(round(float(w), 4) for w in weights - average))
            )
        variables.sort(key=lambda variable: -np.ptp(variable.weights))
        self.scorecard_ = Scorecard(round(intercept, 4), float(churned.mean()), tuple(variables))
        self.classes_ = np.array([0, 1])
        return self

    def _churn_probability(self, table: pd.DataFrame) -> FloatArray:
        return self.scorecard_.probability(table)


class RedFlagRule(_ProbabilityClassifier):
    """What a support team would do without a model: count three obvious warning signs."""

    def fit(self, table: pd.DataFrame, churned: pd.Series) -> Self:
        flags = self.flags(table)
        self.rates_ = np.array(
            [churned[flags == n].mean() if (flags == n).any() else churned.mean() for n in range(4)]
        )
        self.classes_ = np.array([0, 1])
        return self

    @staticmethod
    def flags(table: pd.DataFrame) -> IntArray:
        signs = (
            (table["subscription_type"] == "Free").astype(int)
            + (table["customer_service_inquiries"] == "High").astype(int)
            + (table["weekly_hours"] < 10).astype(int)
        )
        return np.asarray(signs, dtype=np.int64)

    def _churn_probability(self, table: pd.DataFrame) -> FloatArray:
        return np.asarray(self.rates_[self.flags(table)], dtype=np.float64)


def _indicators(bins: Bins, values: pd.Series) -> FloatArray:
    return np.eye(bins.count)[bins.assign(values)]
