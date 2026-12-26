"""From a probability to a decision: whom to call and what it is worth."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn.arrays import FloatArray, IntArray
from churn.scorecard import Scorecard


@dataclass(frozen=True)
class Campaign:
    """The three figures only the business knows, in its own currency."""

    contact_cost: float = 5.0
    customer_value: float = 60.0
    success_rate: float = 0.2

    def __post_init__(self) -> None:
        if not (0 <= self.contact_cost < math.inf and 0 < self.customer_value < math.inf):
            raise ValueError("el coste no puede ser negativo y el valor tiene que ser mayor que 0")
        if not 0 < self.success_rate <= 1:
            raise ValueError("el éxito va de 0 a 1, sin contar el 0")

    @property
    def threshold(self) -> float:
        """Churn probability from which a call pays for itself; above 1, none does."""
        return self.contact_cost / (self.customer_value * self.success_rate)

    def expected_profit(self, probability: FloatArray) -> FloatArray:
        """What each call is expected to leave, before knowing who would have churned."""
        return probability * self.customer_value * self.success_rate - self.contact_cost

    def realised_profit(self, probability: FloatArray, churned: IntArray) -> FloatArray:
        """What calling by this probability leaves per customer once outcomes are known."""
        called = probability > self.threshold
        return np.where(called, self.expected_profit(churned.astype(float)), 0.0)


def call_list(
    table: pd.DataFrame,
    scorecard: Scorecard,
    campaign: Campaign,
    real_churn_rate: float | None = None,
) -> pd.DataFrame:
    """Rank the customers by expected profit, keeping the columns of the input."""
    probability = scorecard.probability(table, real_churn_rate)
    profit = campaign.expected_profit(probability)
    ranked = table.assign(
        churn_probability=probability.round(4),
        expected_profit=profit.round(2),
        call=probability > campaign.threshold,
    )
    return ranked.iloc[np.argsort(-probability, kind="stable")]
