import io

import pandas as pd
import pytest

from churn.reading import read_customers
from churn.schema import SchemaError


def test_a_spreadsheet_in_spanish_reads_the_same(customers):
    some = customers.head(50)
    english = some.to_csv(index=False).encode()
    spanish = some.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    plain = some.to_csv(index=False, sep=";").encode()

    expected = read_customers(io.BytesIO(english))
    assert expected["weekly_hours"].tolist() == some["weekly_hours"].tolist()
    pd.testing.assert_frame_equal(read_customers(io.BytesIO(spanish)), expected)
    pd.testing.assert_frame_equal(read_customers(io.BytesIO(plain)), expected)


def test_ids_come_back_as_they_were_written():
    table = read_customers(io.BytesIO(b"customer_id,age\n007,30\n1e5,40\n"))
    assert table["customer_id"].tolist() == ["007", "1e5"]


@pytest.mark.parametrize("content", [b"", b"\xff\xfe\x00", b"a,b\n1,2,3\n4\n5,6,7,8"])
def test_a_file_that_is_not_a_csv_is_explained(content):
    with pytest.raises(SchemaError, match="no es un CSV"):
        read_customers(io.BytesIO(content))
