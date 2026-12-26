"""The model that is served: a table of weights, stored as readable JSON.

The score of a customer is the average customer's log-odds plus one weight per variable,
so the reasons behind a prediction are the prediction itself and not an approximation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churn.arrays import FloatArray
from churn.bins import Bins, CategoryBins, NumericBins


@dataclass(frozen=True)
class Variable:
    """One row block of the table: the groups of a variable and what each one adds."""

    name: str
    bins: Bins
    weights: tuple[float, ...]

    def contribution(self, table: pd.DataFrame) -> FloatArray:
        # The extra zero answers index -1: an unseen category counts as an average customer.
        return np.append(self.weights, 0.0)[self.bins.assign(table[self.name])]


@dataclass(frozen=True)
class Scorecard:
    intercept: float
    churn_rate: float
    variables: tuple[Variable, ...]
    origin: dict[str, Any] = field(default_factory=dict)

    @property
    def inputs(self) -> tuple[str, ...]:
        """Columns the model needs; any other column is ignored."""
        return tuple(variable.name for variable in self.variables)

    def contributions(self, table: pd.DataFrame) -> pd.DataFrame:
        """Log-odds each variable adds per customer, against the average customer."""
        return pd.DataFrame(
            {variable.name: variable.contribution(table) for variable in self.variables},
            index=table.index,
        )

    def probability(self, table: pd.DataFrame, real_churn_rate: float | None = None) -> FloatArray:
        """Churn probability, moved to ``real_churn_rate`` when the business has another one."""
        score = self.intercept + self.contributions(table).to_numpy().sum(axis=1)
        if real_churn_rate is not None:
            score = score + _logit(real_churn_rate) - _logit(self.churn_rate)
        return np.asarray(1 / (1 + np.exp(-score)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        content = {
            "origin": self.origin,
            "churn_rate": self.churn_rate,
            "intercept": self.intercept,
            "variables": [_dump(variable) for variable in self.variables],
        }
        path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Scorecard:
        content = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            intercept=content["intercept"],
            churn_rate=content["churn_rate"],
            variables=tuple(_parse(entry) for entry in content["variables"]),
            origin=content["origin"],
        )


def _logit(rate: float) -> float:
    if not 0 < rate < 1:
        raise ValueError(f"la tasa de abandono va entre 0 y 1, no {rate:g}")
    return float(np.log(rate / (1 - rate)))


def _dump(variable: Variable) -> dict[str, Any]:
    bins = variable.bins
    groups = (
        {"edges": list(bins.edges)}
        if isinstance(bins, NumericBins)
        else {"groups": [list(group) for group in bins.groups]}
    )
    return {"name": variable.name, **groups, "weights": list(variable.weights)}


def _parse(entry: dict[str, Any]) -> Variable:
    bins: Bins = (
        NumericBins(tuple(entry["edges"]))
        if "edges" in entry
        else CategoryBins(tuple(tuple(group) for group in entry["groups"]))
    )
    if bins.count != len(entry["weights"]):
        raise ValueError(f"{entry['name']}: {bins.count} groups, {len(entry['weights'])} weights")
    return Variable(entry["name"], bins, tuple(entry["weights"]))
