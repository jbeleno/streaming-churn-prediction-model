"""Nested cross-validation: every customer is scored by a model that never saw them.

The inner folds tune, the outer folds test. Preprocessing, cuts and tuning all happen
inside the training side, so no figure in the report comes from data used to build it.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from churn.arrays import FloatArray
from churn.candidates import SEED, Candidate

OUTER_FOLDS = 5
INNER_FOLDS = 3


@dataclass(frozen=True)
class OutOfFold:
    """Honest predictions of a candidate, and the settings chosen in each outer fold."""

    candidate: Candidate
    probability: FloatArray
    settings: tuple[dict[str, Any], ...]
    seconds: float
    size_kb: float


def tune(
    candidate: Candidate, table: pd.DataFrame, churned: pd.Series
) -> tuple[Any, dict[str, Any]]:
    """Fit on all the rows given, choosing settings by log loss, which rewards calibration."""
    if not candidate.grid:
        return clone(candidate.estimator).fit(table, churned), {}
    folds = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED)
    search = GridSearchCV(
        candidate.estimator, candidate.grid, scoring="neg_log_loss", cv=folds, error_score="raise"
    ).fit(table, churned)
    return search.best_estimator_, dict(search.best_params_)


def out_of_fold(candidate: Candidate, table: pd.DataFrame, churned: pd.Series) -> OutOfFold:
    probability = np.empty(len(table))
    settings = []
    size = 0
    started = time.perf_counter()
    folds = StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(table, churned):
        model, chosen = tune(candidate, table.iloc[train], churned.iloc[train])
        probability[test] = model.predict_proba(table.iloc[test])[:, 1]
        settings.append(chosen)
        size = len(pickle.dumps(model))
    seconds = time.perf_counter() - started
    return OutOfFold(candidate, probability, tuple(settings), seconds, size / 1024)
