import numpy as np
import pandas as pd

from churn.binning import learn_bins
from churn.bins import CategoryBins, NumericBins


def test_a_step_in_churn_becomes_a_cut(random):
    hours = pd.Series(random.uniform(0, 50, 20_000))
    churned = pd.Series(random.random(20_000) < np.where(hours <= 10, 0.8, 0.3)).astype(int)

    bins = learn_bins(hours, churned, min_gain=1e-3)

    assert isinstance(bins, NumericBins)
    assert len(bins.edges) == 1
    assert abs(bins.edges[0] - 10) < 0.2


def test_categories_that_behave_alike_share_a_group(random):
    plan = pd.Series(random.choice(["Free", "Premium", "Family"], 20_000))
    churned = pd.Series(random.random(20_000) < np.where(plan == "Free", 0.8, 0.3)).astype(int)

    bins = learn_bins(plan, churned, min_gain=1e-3)

    assert isinstance(bins, CategoryBins)
    assert [set(group) for group in bins.groups] == [{"Premium", "Family"}, {"Free"}]


def test_a_variable_without_signal_is_dropped(random):
    noise = pd.Series(random.uniform(0, 1, 20_000))
    churned = pd.Series(random.integers(0, 2, 20_000))

    assert learn_bins(noise, churned, min_gain=3e-4) is None


def test_a_value_on_the_edge_belongs_to_the_lower_group():
    assert NumericBins((5.0, 10.0)).assign(pd.Series([0, 5, 5.1, 10, 11])).tolist() == [
        0,
        0,
        1,
        1,
        2,
    ]


def test_an_unknown_category_belongs_to_no_group():
    assert CategoryBins((("a",), ("b", "c"))).assign(pd.Series(["c", "z", "a"])).tolist() == [
        1,
        -1,
        0,
    ]
