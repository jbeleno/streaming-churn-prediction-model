import io
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import pytest
from customers import read_customers
from streamlit.testing.v1 import AppTest

from churn.dataset import ROOT
from churn.schema import SchemaError


@pytest.fixture
def demo() -> AppTest:
    app = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=30).run()
    assert not app.exception
    return app


def test_the_first_screen_already_has_an_answer(demo):
    assert "Llama a " in demo.subheader[0].value
    assert len(demo.dataframe[0].value) == 200


def test_an_expensive_call_leaves_nobody_to_call(demo):
    demo.number_input[0].set_value(500.0).run()

    assert not demo.exception
    assert demo.subheader[0].value == "Con estas cifras no compensa llamar a nadie"


def test_the_churn_rate_reaches_the_customer_tab(demo):
    before = demo.subheader[1].value
    demo.selectbox[0].set_value(demo.selectbox[0].options[500]).run()
    usual = demo.subheader[1].value
    demo.slider[1].set_value(5).run()

    assert before != usual
    assert _risk(demo.subheader[1].value) < _risk(usual)


def test_customers_without_an_id_are_numbered(scorecard, customers):
    file = io.BytesIO(customers.drop(columns="customer_id").head(3).to_csv(index=False).encode())

    assert read_customers(file, scorecard)["customer_id"].tolist() == [1, 2, 3]


@pytest.mark.parametrize("content", [b"", b"\xff\xfe\x00", b"a,b\n1,2,3\n4\n5,6,7,8"])
def test_a_file_that_is_not_a_csv_is_explained(scorecard, content):
    with pytest.raises(SchemaError):
        read_customers(io.BytesIO(content), scorecard)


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


def test_the_demo_only_answers_this_computer_and_frees_its_port(tmp_path):
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    command = [str(Path(sys.executable).with_name("churn")), "demo", "--port", str(port)]
    environment = os.environ | {"STREAMLIT_SERVER_HEADLESS": "true"}
    with (tmp_path / "said").open("w+") as said:
        server = subprocess.Popen(command, env=environment, stdout=said, cwd=tmp_path)
        try:
            assert answers(port, within=30)
        finally:
            server.terminate()
            server.wait(timeout=10)
        said.seek(0)
        assert "Network URL" not in said.read()
    assert not answers(port, within=0.5)
