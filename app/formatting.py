"""Spanish number formats."""


def decimal(value: float, digits: int) -> str:
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def whole(value: float) -> str:
    return decimal(value, 0)


def money(value: float) -> str:
    sign = "−" if round(value) < 0 else ""
    return f"{sign}\\${whole(abs(value))}"
