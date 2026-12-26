import numpy as np

from churn.campaign import Campaign
from churn.evaluation import rate_scenario


def test_ignoring_the_real_churn_rate_costs_money(random):
    risk = random.random(50_000)
    churned = (random.random(50_000) < risk).astype(np.int64)

    scenario = rate_scenario(0.05, risk, churned, Campaign())

    assert scenario.profit_corrected > 0 > scenario.profit_uncorrected
