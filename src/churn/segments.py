"""Where the model fails: the same figures, group by group."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn.arrays import FloatArray, IntArray
from churn.metrics import WeightedAuc


@dataclass(frozen=True)
class Segment:
    variable: str
    group: str
    customers: int
    churn_rate: float
    predicted_rate: float
    auc: float
    missed: float
    false_alarms: float


def by_segment(table: pd.DataFrame, churned: IntArray, probability: FloatArray) -> list[Segment]:
    """``missed`` is the share of leavers under 0.5; ``false_alarms``, of stayers over it."""
    return [
        _measure(variable, group, churned[rows], probability[rows])
        for variable, groups in _groupings(table).items()
        for group, rows in _split(groups)
    ]


def _groupings(table: pd.DataFrame) -> dict[str, pd.Series]:
    years = -table["signup_date"] / 365
    return {
        "Plan": table["subscription_type"],
        "Consultas a soporte": table["customer_service_inquiries"],
        "Horas a la semana": _bands(
            table["weekly_hours"], (5, 10, 40), ("hasta 5", "de 5 a 10", "de 10 a 40", "más de 40")
        ),
        "Edad": _bands(
            table["age"], (24, 34, 60), ("hasta 24", "de 25 a 34", "de 35 a 60", "61 o más")
        ),
        "Años de alta": _bands(years, (1, 3), ("hasta 1", "de 1 a 3", "más de 3")),
    }


def _bands(values: pd.Series, cuts: tuple[int, ...], names: tuple[str, ...]) -> pd.Series:
    return pd.cut(values, [-np.inf, *cuts, np.inf], labels=list(names))


def _split(groups: pd.Series) -> Iterator[tuple[str, IntArray]]:
    for name, rows in groups.groupby(groups, observed=True).indices.items():
        yield str(name), np.asarray(rows)


def _measure(variable: str, group: str, churned: IntArray, probability: FloatArray) -> Segment:
    flagged = probability >= 0.5
    return Segment(
        variable=variable,
        group=group,
        customers=len(churned),
        churn_rate=float(churned.mean()),
        predicted_rate=float(probability.mean()),
        auc=WeightedAuc(churned, probability)(np.ones(len(churned))),
        missed=float((~flagged[churned == 1]).mean()),
        false_alarms=float(flagged[churned == 0].mean()),
    )
