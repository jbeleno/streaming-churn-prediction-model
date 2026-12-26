import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from churn.bins import CategoryBins, NumericBins
from churn.estimators import ScorecardClassifier
from churn.schema import FEATURES, TARGET
from churn.scorecard import Scorecard, Variable

TINY = Scorecard(
    intercept=0.0,
    churn_rate=0.5,
    variables=(
        Variable("hours", NumericBins((10.0,)), (1.0, -1.0)),
        Variable("plan", CategoryBins((("Premium",), ("Free",))), (-0.5, 0.5)),
    ),
)


def test_the_risk_is_the_sum_of_the_weights():
    table = pd.DataFrame({"hours": [3, 30], "plan": ["Free", "Premium"]})

    assert TINY.probability(table) == pytest.approx([1 / (1 + np.exp(-1.5)), 1 / (1 + np.exp(1.5))])


def test_an_unknown_category_counts_as_the_average_customer():
    table = pd.DataFrame({"hours": [3], "plan": ["Corporate"]})

    assert TINY.contributions(table)["plan"].tolist() == [0.0]


def test_the_risk_moves_to_the_real_churn_rate():
    average = pd.DataFrame({"hours": [3, 30], "plan": ["?", "?"]})
    risk = TINY.probability(average, real_churn_rate=0.05)

    odds = risk / (1 - risk)
    assert odds == pytest.approx(np.exp([1, -1]) * 0.05 / 0.95)


@pytest.mark.parametrize("rate", [0, 1, -0.1, 5])
def test_an_impossible_churn_rate_is_rejected(rate):
    with pytest.raises(ValueError, match="entre 0 y 1"):
        TINY.probability(pd.DataFrame({"hours": [1], "plan": ["Free"]}), real_churn_rate=rate)


def test_the_file_keeps_the_model_exact(tmp_path, customers):
    model = ScorecardClassifier(min_gain=3e-4).fit(customers[list(FEATURES)], customers[TARGET])
    path = tmp_path / "scorecard.json"

    model.scorecard_.save(path)

    np.testing.assert_array_equal(
        Scorecard.load(path).probability(customers), model.predict_proba(customers)[:, 1]
    )


def test_the_risks_add_up_to_the_customers_who_left(customers):
    model = ScorecardClassifier().fit(customers[list(FEATURES)], customers[TARGET])

    risk = model.predict_proba(customers)[:, 1]
    assert risk.mean() == pytest.approx(customers[TARGET].mean(), abs=0.001)


def test_a_file_with_missing_weights_is_rejected(tmp_path):
    path = tmp_path / "scorecard.json"
    TINY.save(path)
    path.write_text(path.read_text().replace('"edges": [\n        10.0\n      ]', '"edges": []'))

    with pytest.raises(ValueError, match="1 groups, 2 weights"):
        Scorecard.load(path)


def test_the_published_model_separates_leavers(scorecard, customers):
    assert roc_auc_score(customers[TARGET], scorecard.probability(customers)) > 0.93


def test_weights_are_relative_to_the_average_customer(scorecard, customers):
    assert scorecard.contributions(customers).mean().abs().max() < 0.1
