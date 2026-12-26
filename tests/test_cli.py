import json

import pandas as pd
import pytest

from churn.cli import main
from churn.dataset import TEST_CSV


@pytest.fixture
def unlabelled(tmp_path):
    path = tmp_path / "customers.csv"
    pd.read_csv(TEST_CSV, nrows=300).to_csv(path, index=False)
    return path


def test_plan_writes_who_to_call_and_why(unlabelled, tmp_path, capsys):
    output = tmp_path / "calls.csv"

    assert main(["plan", "--input", str(unlabelled), "--output", str(output)]) == 0

    calls = pd.read_csv(output)
    assert list(calls) == ["customer_id", "call", "churn_probability", "expected_profit", "reasons"]
    assert len(calls) == 300
    assert calls.loc[calls["call"], "reasons"].notna().all()
    said = capsys.readouterr().out
    assert f"Llama a {calls['call'].sum()} de 300" in said
    assert "(riesgo de más del 41,7 %)" in said


def test_explain_prints_the_reasons_of_one_customer(unlabelled, capsys):
    assert main(["explain", "--input", str(unlabelled), "--customer", "200000"]) == 0
    assert "Cliente 200000:" in capsys.readouterr().out


def test_an_unknown_customer_is_an_error(unlabelled, capsys):
    assert main(["explain", "--input", str(unlabelled), "--customer", "1"]) == 2
    assert "hay 0 clientes con id 1" in capsys.readouterr().err


def test_a_broken_table_lists_its_problems(unlabelled, tmp_path, capsys):
    pd.read_csv(unlabelled).drop(columns="weekly_hours").to_csv(unlabelled, index=False)

    assert main(["plan", "--input", str(unlabelled), "--output", str(tmp_path / "x.csv")]) == 2
    assert "faltan columnas: weekly_hours" in capsys.readouterr().err
    assert not (tmp_path / "x.csv").exists()


def test_the_list_never_replaces_the_customers(unlabelled, capsys):
    before = unlabelled.read_text()

    assert main(["plan", "--input", str(unlabelled), "--output", str(unlabelled)]) == 2
    assert "pisaría tu tabla" in capsys.readouterr().err
    assert unlabelled.read_text() == before


def test_a_port_that_does_not_exist_is_rejected(capsys):
    with pytest.raises(SystemExit):
        main(["demo", "--port", "70000"])
    assert "de 1 a 65535" in capsys.readouterr().err


def test_reproduce_writes_model_and_report(tmp_path):
    arguments = ["reproduce", "--sample", "1500", "--threads", "2", "--output", str(tmp_path)]

    assert main(arguments) == 0

    metrics = json.loads((tmp_path / "docs" / "metricas.json").read_text())
    assert metrics["rows"] == 1500
    assert [model["key"] for model in metrics["models"]][:3] == [
        "majority",
        "red_flags",
        "scorecard",
    ]
    assert (tmp_path / "models" / "scorecard.json").exists()
    assert {path.name for path in (tmp_path / "docs" / "img").iterdir()} == {
        "calibracion.svg",
        "comparacion.svg",
        "tabla-de-puntos.svg",
    }


def test_customers_may_have_any_kind_of_id(unlabelled, capsys):
    table = pd.read_csv(unlabelled)
    table.assign(customer_id=[f"A{n}" for n in range(len(table))]).to_csv(unlabelled, index=False)

    assert main(["explain", "--input", str(unlabelled), "--customer", "A7"]) == 0
    assert "Cliente A7:" in capsys.readouterr().out
