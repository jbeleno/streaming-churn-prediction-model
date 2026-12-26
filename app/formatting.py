"""Amounts of money, written so that Streamlit does not take the $ for a formula."""

from churn.numbers import number


def money(value: float) -> str:
    sign = "−" if round(value) < 0 else ""
    return f"{sign}\\${number(abs(value))}"
