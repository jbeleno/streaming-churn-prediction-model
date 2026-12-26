import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from churn.candidates import Candidate
from churn.estimators import RedFlagRule
from churn.schema import FEATURES, TARGET
from churn.validation import out_of_fold


class Memoriser(ClassifierMixin, BaseEstimator):
    """Answers perfectly for rows it was trained on and 0.5 for the rest."""

    def fit(self, table, churned):
        self.seen_ = dict(zip(table["row"], churned, strict=True))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, table):
        churn = np.array([self.seen_.get(row, 0.5) for row in table["row"]], dtype=float)
        return np.column_stack([1 - churn, churn])


def test_no_customer_is_scored_by_a_model_that_saw_them(random):
    table = pd.DataFrame({"row": np.arange(500)})
    churned = pd.Series(random.integers(0, 2, 500))

    found = out_of_fold(Candidate("cheat", "Cheat", Memoriser()), table, churned)

    assert (found.probability == 0.5).all()


def test_the_rule_learns_one_rate_per_number_of_flags(customers):
    rule = RedFlagRule().fit(customers[list(FEATURES)], customers[TARGET])

    assert np.all(np.diff(rule.rates_) > 0)
    assert rule.predict_proba(customers).sum(axis=1) == pytest.approx(1)
