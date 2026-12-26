import numpy as np
import pytest

from churn.bins import CategoryBins, NumericBins
from churn.explain import UNSEEN, explain, warning_signs
from churn.wording import describe_groups


def test_reasons_add_up_to_the_risk(scorecard, customers):
    customer = customers.head(1)
    score = scorecard.intercept + sum(reason.weight for reason in explain(customer, scorecard))

    assert 1 / (1 + np.exp(-score)) == pytest.approx(scorecard.probability(customer)[0])


def test_removing_a_reason_to_leave_lowers_the_risk(scorecard, customers):
    customer = customers.head(1)
    risk = scorecard.probability(customer)[0]

    assert all((r.risk_without < risk) == (r.weight > 0) for r in explain(customer, scorecard))


def test_only_reasons_to_leave_are_warning_signs(scorecard, customers):
    signs = warning_signs(customers, scorecard)
    pushes = (scorecard.contributions(customers) > 0).sum(axis=1).clip(upper=3)

    shown = signs.map(lambda line: len(line.split(" · ")) if line else 0)
    assert (shown == pushes).all()


def test_an_unknown_category_is_said_out_loud(scorecard, customers):
    customer = customers.head(1).assign(subscription_type="Corporate")

    groups = {reason.variable: reason.group for reason in explain(customer, scorecard)}
    assert groups["subscription_type"] == UNSEEN


def test_explaining_needs_exactly_one_customer(scorecard, customers):
    with pytest.raises(ValueError, match="one customer, got 2"):
        explain(customers.head(2), scorecard)


@pytest.mark.parametrize(
    ("variable", "bins", "phrases"),
    [
        ("weekly_hours", NumericBins((4.98, 40.0)), ["menos de 5", "de 5 a 40", "más de 40"]),
        ("song_skip_rate", NumericBins((0.7,)), ["menos de 70 %", "más de 70 %"]),
        ("age", NumericBins((24.5, 25.5, 60.5)), ["24 o menos", "25", "de 26 a 60", "61 o más"]),
        ("signup_date", NumericBins((-365.5,)), ["-366 o menos", "-365 o más"]),
        (
            "subscription_type",
            CategoryBins((("Family", "Premium"), ("Free",))),
            ["Familiar o Premium", "Gratis"],
        ),
    ],
)
def test_groups_read_like_plain_language(variable, bins, phrases):
    assert describe_groups(variable, bins) == phrases
