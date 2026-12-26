import io
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import pytest
from customers import read_upload
from streamlit.testing.v1 import AppTest

from churn.dataset import ROOT


@pytest.fixture
def demo() -> AppTest:
    app = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=30).run()
    assert not app.exception
    return app


def test_the_first_screen_already_has_an_answer(demo):
    # In the first column, which is what a phone shows on top.
    assert "Llama a " in demo.tabs[0].columns[0].subheader[0].value
    assert len(demo.dataframe[0].value) == 200


def test_the_file_has_the_whole_list_and_not_only_the_rows_on_screen(monkeypatch):
    files = {}
    monkeypatch.setattr(
        "streamlit.download_button", lambda _, data, name, *__, **___: files.update({name: data})
    )
    app = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=30).run()

    called = int(app.subheader[0].value.split()[2])
    assert called > 200
    assert len(pd.read_csv(io.StringIO(files["llamadas.csv"]))) == called


def test_an_expensive_call_leaves_nobody_to_call(demo):
    demo.number_input[0].set_value(500.0).run()

    assert not demo.exception
    assert demo.subheader[0].value == "Con estas cifras no compensa llamar a nadie"


def test_a_file_that_cannot_be_used_says_what_to_do_next(monkeypatch):
    file = io.BytesIO(b"customer_id,age\n1,30\n")
    file.name = "clientes.csv"
    monkeypatch.setattr("streamlit.file_uploader", lambda *_, **__: file)
    app = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=30).run()

    # Under the heading, not squeezed into its column.
    assert not any(column.error for column in app.columns)
    assert "weekly_hours" in app.error[0].value
    assert "súbelo otra vez" in app.error[0].value
    assert not app.tabs


def test_the_churn_rate_reaches_the_customer_tab(demo):
    before = demo.subheader[1].value
    demo.selectbox[0].set_value(demo.selectbox[0].options[500]).run()
    usual = demo.subheader[1].value
    demo.slider[1].set_value(5).run()

    assert before != usual
    assert _risk(demo.subheader[1].value) < _risk(usual)


def test_customers_without_an_id_are_numbered(scorecard, customers):
    file = io.BytesIO(customers.drop(columns="customer_id").head(3).to_csv(index=False).encode())

    assert read_upload(file, scorecard)["customer_id"].tolist() == [1, 2, 3]


def _risk(title: str) -> int:
    return int(title.split("%", maxsplit=1)[0])


def answers(port: int, within: float) -> bool:
    limit = time.monotonic() + within
    while time.monotonic() < limit:
        try:
            with urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1):
                return True
        except OSError:
            time.sleep(0.1)
    return False


def test_the_demo_opens_without_questions_on_this_computer_only(tmp_path):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    command = [str(Path(sys.executable).with_name("churn")), "demo", "--port", str(port)]
    for opener in ("open", "xdg-open"):
        (tmp_path / opener).write_text("#!/bin/sh\n")
        (tmp_path / opener).chmod(0o755)
    # Someone who never used Streamlit, and no browser popping up during the tests.
    environment = os.environ | {"HOME": str(tmp_path), "PATH": f"{tmp_path}:{os.environ['PATH']}"}
    with (tmp_path / "said").open("w+") as said:
        server = subprocess.Popen(
            command, env=environment, stdin=subprocess.DEVNULL, stdout=said, cwd=tmp_path
        )
        try:
            assert answers(port, within=30)
        finally:
            server.terminate()
            server.wait(timeout=10)
        said.seek(0)
        text = said.read()
    assert f"http://localhost:{port}" in text
    assert "Network URL" not in text
    assert "Email" not in text
    assert not answers(port, within=0.5)
