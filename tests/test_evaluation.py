from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from churn.campaign import Campaign
from churn.candidates import Candidate
from churn.evaluation import AUC_MARGIN, evaluate, rate_scenario, simplest_within_margin
from churn.schema import FEATURES, TARGET


def test_a_customer_counts_as_leaving_from_an_even_chance(customers):
    left = customers[TARGET] == 1
    table = pd.concat([customers[left].head(330), customers[~left].head(270)])
    prior = Candidate("prior", "Prior", DummyClassifier(strategy="prior"))

    [model] = evaluate((prior,), table[list(FEATURES)], table[TARGET], Campaign()).models

    assert model.accuracy == model.precision == pytest.approx(0.55)
    assert model.recall == 1


def test_a_campaign_where_no_call_pays_off_has_figures_too(random):
    risk = random.random(1000)

    scenario = rate_scenario(0.05, risk, (risk > 0.5).astype(np.int64), Campaign(contact_cost=50))

    assert scenario.precision_corrected is None
    assert scenario.called_corrected == scenario.profit_corrected == 0


def test_ignoring_the_real_churn_rate_costs_money(random):
    risk = random.random(50_000)
    churned = (random.random(50_000) < risk).astype(np.int64)

    scenario = rate_scenario(0.05, risk, churned, Campaign())

    assert scenario.profit_corrected > 0 > scenario.profit_uncorrected


@pytest.mark.parametrize(
    ("lost", "chosen"), [(0.5 * AUC_MARGIN, "simple"), (2 * AUC_MARGIN, "heavy")]
)
def test_the_simplest_model_wins_unless_it_loses_too_much(lost, chosen):
    models = tuple(
        SimpleNamespace(key=key, auc=SimpleNamespace(value=value))
        for key, value in (
            ("simple", 0.9 - lost),
            ("heavy", 0.9),
            ("heaviest", 0.9 - AUC_MARGIN / 4),
        )
    )

    assert simplest_within_margin(models) == chosen
