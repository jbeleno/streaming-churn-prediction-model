"""Numbers as they are written in Spanish."""


def number(value: float, digits: int = 0) -> str:
    text = f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))
    return text.replace("-", "−")


def percent(rate: float, digits: int = 0) -> str:
    return f"{number(100 * rate, digits)} %"
