"""Why a customer gets the risk they get, read straight from the scorecard."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn.scorecard import Scorecard
from churn.wording import VARIABLES, describe_groups

UNSEEN = "valor que el modelo no conoce"


@dataclass(frozen=True)
class Reason:
    """One variable of one customer; positive ``weight`` pushes towards leaving."""

    variable: str
    group: str
    weight: float
    risk_without: float


def explain(
    customer: pd.DataFrame, scorecard: Scorecard, real_churn_rate: float | None = None
) -> list[Reason]:
    """Every variable of a single customer, strongest effect first."""
    if len(customer) != 1:
        raise ValueError(f"expected one customer, got {len(customer)}")
    risk = float(scorecard.probability(customer, real_churn_rate)[0])
    score = np.log(risk / (1 - risk))
    weights = scorecard.contributions(customer).to_numpy()[0]
    groups = _group_names(customer, scorecard).to_numpy()[0]
    reasons = [
        Reason(name, group, float(weight), float(1 / (1 + np.exp(weight - score))))
        for name, group, weight in zip(scorecard.inputs, groups, weights, strict=True)
    ]
    return sorted(reasons, key=lambda reason: -abs(reason.weight))


def warning_signs(table: pd.DataFrame, scorecard: Scorecard, top: int = 3) -> pd.Series:
    """The strongest reasons to leave of every customer, as one line of text each."""
    weights = scorecard.contributions(table).to_numpy()
    groups = _group_names(table, scorecard).to_numpy()
    names = np.array([VARIABLES[name] for name in scorecard.inputs])
    order = np.argsort(-weights, axis=1)[:, :top]
    rows = np.arange(len(table))[:, None]
    phrases = names[order] + ": " + groups[rows, order].astype(str)
    raises_risk = weights[rows, order] > 0
    lines = [" · ".join(row[keep]) for row, keep in zip(phrases, raises_risk, strict=True)]
    return pd.Series(lines, index=table.index, dtype="str")


def _group_names(table: pd.DataFrame, scorecard: Scorecard) -> pd.DataFrame:
    return pd.DataFrame(
        {
            v.name: np.array([*describe_groups(v.name, v.bins), UNSEEN], dtype=object)[
                v.bins.assign(table[v.name])
            ]
            for v in scorecard.variables
        },
        index=table.index,
    )
