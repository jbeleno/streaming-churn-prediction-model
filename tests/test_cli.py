import json
import socket

import pandas as pd
import pytest

from churn.cli import main
from churn.dataset import SCORECARD_JSON, TEST_CSV, TRAIN_CSV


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


def test_the_real_churn_rate_shortens_the_list(unlabelled, tmp_path):
    called = []
    for rate in ("0.5", "0.05"):
        output = tmp_path / f"{rate}.csv"
        options = ["--output", str(output), "--churn-rate", rate]
        assert main(["plan", "--input", str(unlabelled), *options]) == 0
        called.append(pd.read_csv(output)["call"].sum())

    assert called[0] > 2 * called[1] > 0


def test_the_list_never_replaces_the_customers(unlabelled, capsys):
    before = unlabelled.read_text()

    assert main(["plan", "--input", str(unlabelled), "--output", str(unlabelled)]) == 2
    assert "pisaría tu tabla" in capsys.readouterr().err
    assert unlabelled.read_text() == before


@pytest.mark.parametrize(
    ("source", "output", "said"),
    [
        ("nothing.csv", "calls.csv", "no existe"),
        (".", "calls.csv", "es una carpeta, no un archivo"),
        ("customers.csv", "nowhere/calls.csv", "no existe la carpeta"),
    ],
)
def test_a_wrong_path_is_explained(unlabelled, capsys, source, output, said):
    folder = unlabelled.parent

    assert main(["plan", "--input", str(folder / source), "--output", str(folder / output)]) == 2
    assert said in capsys.readouterr().err


def test_a_port_that_does_not_exist_is_rejected(capsys):
    with pytest.raises(SystemExit):
        main(["demo", "--port", "70000"])
    assert "de 1 a 65535" in capsys.readouterr().err


def test_a_taken_port_is_explained(capsys):
    with socket.create_server(("127.0.0.1", 0)) as other:
        port = other.getsockname()[1]
        assert main(["demo", "--port", str(port)]) == 2
    assert f"el puerto {port} está ocupado" in capsys.readouterr().err


def test_a_trial_writes_model_and_report_apart_from_the_published_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    published = SCORECARD_JSON.read_bytes()

    pd.read_csv(TRAIN_CSV, nrows=2000).to_csv("mine.csv", index=False)

    options = ["--train-csv", "mine.csv", "--sample", "1500", "--threads", "2"]
    assert main(["reproduce", *options]) == 0

    assert SCORECARD_JSON.read_bytes() == published
    trial = tmp_path / "prueba"
    page = (trial / "docs" / "evaluacion.md").read_text()
    assert "Los datos son simulados" not in page
    metrics = json.loads((trial / "docs" / "metricas.json").read_text())
    assert ("No es el que se guarda" in page) == (metrics["chosen"] != "scorecard")
    assert metrics["rows"] == 1500
    assert [model["key"] for model in metrics["models"]][:3] == [
        "majority",
        "red_flags",
        "scorecard",
    ]
    assert (trial / "models" / "scorecard.json").exists()
    assert {path.name for path in (trial / "docs" / "img").iterdir()} == {
        "calibracion.svg",
        "comparacion.svg",
        "tabla-de-puntos.svg",
    }


def test_customers_may_have_any_kind_of_id(unlabelled, capsys):
    table = pd.read_csv(unlabelled)
    table.assign(customer_id=[f"A{n}" for n in range(len(table))]).to_csv(unlabelled, index=False)

    assert main(["explain", "--input", str(unlabelled), "--customer", "A7"]) == 0
    assert "Cliente A7:" in capsys.readouterr().out
