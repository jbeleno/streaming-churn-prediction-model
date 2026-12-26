import numpy as np
import pytest

from churn.campaign import Campaign, call_list


def test_a_call_pays_off_from_the_break_even_risk():
    campaign = Campaign(contact_cost=5, customer_value=50, success_rate=0.2)

    assert campaign.threshold == pytest.approx(0.5)
    assert campaign.expected_profit(np.array([0.4, 0.5, 0.6])) == pytest.approx([-1, 0, 1])


def test_only_calls_made_cost_or_leave_money():
    campaign = Campaign(contact_cost=5, customer_value=50, success_rate=0.2)
    risk, churned = np.array([0.9, 0.9, 0.1]), np.array([1, 0, 1])

    assert campaign.realised_profit(risk, churned).tolist() == [5, -5, 0]


@pytest.mark.parametrize(
    "broken",
    [
        {"contact_cost": -1},
        {"contact_cost": float("nan")},
        {"customer_value": 0},
        {"customer_value": float("inf")},
        {"success_rate": 0},
        {"success_rate": float("nan")},
    ],
)
def test_impossible_campaigns_are_rejected(broken):
    with pytest.raises(ValueError, match=r"el valor tiene que ser|el éxito va"):
        Campaign(**broken)


def test_the_list_goes_from_most_to_least_profitable(scorecard, customers):
    ranked = call_list(customers, scorecard, Campaign())

    assert ranked["expected_profit"].is_monotonic_decreasing
    assert (ranked.loc[ranked["call"], "expected_profit"] >= 0).all()
    assert (ranked.loc[~ranked["call"], "expected_profit"] <= 0).all()
    assert set(ranked["customer_id"]) == set(customers["customer_id"])


def test_fewer_calls_pay_off_when_fewer_customers_leave(scorecard, customers):
    usual = call_list(customers, scorecard, Campaign())["call"].sum()
    rare = call_list(customers, scorecard, Campaign(), real_churn_rate=0.05)["call"].sum()

    assert 0 < rare < usual / 2
