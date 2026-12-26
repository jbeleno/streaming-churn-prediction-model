import io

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
