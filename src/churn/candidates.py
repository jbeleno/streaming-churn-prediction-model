"""The models under comparison, from no model at all to the heaviest one."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn.estimators import RedFlagRule, ScorecardClassifier
from churn.schema import CATEGORICAL, NUMERIC

SEED = 42
# The only one the package can use without scikit-learn, whatever wins the comparison.
SERVED = "scorecard"


@dataclass(frozen=True)
class Candidate:
    """A model and the settings its tuning may choose from."""

    key: str
    label: str
    estimator: Any
    grid: dict[str, list[Any]] = field(default_factory=dict)


def candidates(threads: int) -> tuple[Candidate, ...]:
    """Every candidate, ordered from simplest to most complex."""
    # Imported here so that serving the scorecard does not need XGBoost's OpenMP library.
    from xgboost import XGBClassifier

    return (
        Candidate("majority", "Clase mayoritaria", DummyClassifier(strategy="prior")),
        Candidate("red_flags", "Regla de 3 alarmas", RedFlagRule()),
        Candidate(
            "scorecard",
            "Tabla de puntos",
            ScorecardClassifier(),
            {"min_gain": [3e-5, 1e-4, 3e-4]},
        ),
        Candidate(
            "logistic",
            "Regresión logística",
            _one_hot(LogisticRegression(max_iter=1000)),
            {"logisticregression__alpha": [0.1, 1.0, 10.0]},
        ),
        Candidate(
            "random_forest",
            "Random Forest",
            _one_hot(RandomForestClassifier(150, n_jobs=threads, random_state=SEED)),
            {"randomforestclassifier__min_samples_leaf": [5, 20]},
        ),
        Candidate(
            "xgboost",
            "XGBoost",
            _one_hot(
                XGBClassifier(
                    learning_rate=0.05,
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=threads,
                    random_state=SEED,
                )
            ),
            {"xgbclassifier__max_depth": [3, 6], "xgbclassifier__n_estimators": [400, 1000]},
        ),
    )


def _one_hot(model: Any) -> Any:
    return make_pipeline(
        make_column_transformer(
            (StandardScaler(), list(NUMERIC)),
            (OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORICAL)),
        ),
        model,
    )
