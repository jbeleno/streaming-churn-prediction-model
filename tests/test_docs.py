"""The figures people read must be the ones the evaluation wrote."""

import json

import pytest

from churn.dataset import REPORT_DIR, ROOT, TRAIN_CSV, is_original
from churn.report import _number, _percent
from churn.scorecard import Scorecard

README = (ROOT / "README.md").read_text(encoding="utf-8")
METRICS = json.loads((REPORT_DIR / "metricas.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("key", "row"),
    [
        ("majority", "Decir siempre lo mismo"),
        ("red_flags", "Contar tres señales a mano"),
        ("scorecard", "Tabla de puntos (la que se usa)"),
        ("xgboost", "XGBoost"),
    ],
)
def test_the_readme_table_matches_the_evaluation(key, row):
    model = next(model for model in METRICS["models"] if model["key"] == key)
    figures = [
        _number(model["auc"]["value"], 3),
        _percent(model["accuracy"]),
        _number(model["profit_per_1000"]["value"], 0),
    ]
    assert f"| {row} | {' | '.join(figures)} |" in README.replace("**", "")


def test_the_readme_counts_the_weights_and_names_the_columns(scorecard: Scorecard):
    weights = sum(len(variable.weights) for variable in scorecard.variables)

    assert f"una tabla de {weights} números" in README
    assert all(f"`{name}`" in README for name in scorecard.inputs)


def test_the_model_was_trained_on_the_data_of_the_repository(scorecard: Scorecard):
    assert is_original(TRAIN_CSV)
    assert scorecard.origin["rows"] == METRICS["rows"] == 125_000
