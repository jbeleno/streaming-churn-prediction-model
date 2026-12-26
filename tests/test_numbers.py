from churn.numbers import number, percent


def test_numbers_are_written_in_spanish():
    assert number(144785.4) == "144.785"
    assert number(-1234.5, 1) == "−1.234,5"
    assert percent(0.417, 1) == "41,7 %"
