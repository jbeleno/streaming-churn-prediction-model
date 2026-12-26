import numpy as np
import pytest
from sklearn.metrics import log_loss as sklearn_log_loss
from sklearn.metrics import roc_auc_score

from churn.metrics import (
    CalibrationBin,
    WeightedAuc,
    bootstrap,
    calibration,
    calibration_error,
    log_loss,
)


@pytest.fixture
def scored(random):
    probability = random.random(3000).round(2)
    return (random.random(3000) < probability).astype(np.int64), probability


def test_auc_matches_scikit_learn_with_ties_and_weights(scored, random):
    churned, probability = scored
    weights = random.integers(0, 4, 3000).astype(float)

    assert WeightedAuc(churned, probability)(weights) == pytest.approx(
        roc_auc_score(churned, probability, sample_weight=weights)
    )


def test_log_loss_matches_scikit_learn(scored):
    churned, probability = scored
    assert log_loss(churned, probability).mean() == pytest.approx(
        sklearn_log_loss(churned, np.clip(probability, 1e-15, 1 - 1e-15))
    )


def test_the_interval_of_a_mean_has_the_textbook_width(random):
    values = random.normal(size=4000)
    [interval] = bootstrap(lambda weights: np.array([weights @ values / 4000]), 4000)

    assert interval.low < interval.value < interval.high
    assert interval.high - interval.low == pytest.approx(2 * 1.96 / np.sqrt(4000), rel=0.1)


def test_honest_probabilities_are_calibrated_and_inflated_ones_are_not(scored):
    churned, probability = scored
    honest = calibration_error(calibration(churned, probability))
    inflated = calibration_error(calibration(churned, np.sqrt(probability)))

    assert honest < 0.03
    assert inflated > 0.1


def test_errors_in_opposite_directions_do_not_cancel_out():
    bins = [CalibrationBin(0.2, 0.4, 10), CalibrationBin(0.8, 0.6, 30)]

    assert calibration_error(bins) == pytest.approx(0.2)


def test_calibration_goes_from_the_lowest_risk_to_the_highest(scored):
    predicted = [found.predicted for found in calibration(*scored)]

    assert predicted == sorted(predicted)
    assert predicted[0] < 0.1
    assert predicted[-1] > 0.9
