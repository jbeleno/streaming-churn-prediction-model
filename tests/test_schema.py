import pandas as pd
import pytest

from churn.dataset import load_labelled
from churn.schema import SchemaError, validate


def test_the_published_data_is_valid(customers):
    validate(customers)


def test_every_problem_is_reported_at_once(customers):
    broken = customers.head(5).copy()
    broken["age"] = [30, 40, 50, 60, -1]
    broken["weekly_hours"] = [1, 2, None, 4, 200]
    broken["song_skip_rate"] = "mucho"

    with pytest.raises(SchemaError) as caught:
        validate(broken)

    assert caught.value.problems == [
        "age: 1 valores fuera de 0 a 120",
        "weekly_hours: 1 valores vacíos",
        "weekly_hours: 1 valores fuera de 0 a 168",
        "song_skip_rate: tiene que ser un número",
    ]


def test_missing_columns_are_named(customers):
    with pytest.raises(SchemaError, match="faltan columnas: age, location"):
        validate(customers.drop(columns=["age", "location"]))


def test_a_table_without_rows_is_rejected(customers):
    with pytest.raises(SchemaError, match="no tiene filas"):
        validate(customers.head(0))


@pytest.mark.parametrize("outcomes", [[1, 1, 1], [0, 1, 2]])
def test_outcomes_must_be_both_zero_and_one(customers, tmp_path, outcomes):
    path = tmp_path / "train.csv"
    pd.DataFrame(customers.head(3)).assign(churned=outcomes).to_csv(path, index=False)

    with pytest.raises(SchemaError, match="churned"):
        load_labelled(path)
