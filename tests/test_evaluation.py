from types import SimpleNamespace

import numpy as np
import pytest

from churn.campaign import Campaign
from churn.evaluation import AUC_MARGIN, rate_scenario, simplest_within_margin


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
