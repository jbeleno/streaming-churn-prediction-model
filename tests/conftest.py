import numpy as np
import pandas as pd
import pytest

from churn.dataset import SCORECARD_JSON, TRAIN_CSV
from churn.scorecard import Scorecard


@pytest.fixture(scope="session")
def customers() -> pd.DataFrame:
    """The first labelled rows of the real file."""
    return pd.read_csv(TRAIN_CSV, nrows=6000)


@pytest.fixture(scope="session")
def scorecard() -> Scorecard:
    """The model published in the repository."""
    return Scorecard.load(SCORECARD_JSON)


@pytest.fixture
def random() -> np.random.Generator:
    return np.random.default_rng(7)
