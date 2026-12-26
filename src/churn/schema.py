"""Shape of a customers table and the checks that run before it is scored."""

from __future__ import annotations

import pandas as pd

ID = "customer_id"
TARGET = "churned"

NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "age": (0, 120),
    "weekly_hours": (0, 168),
    "average_session_length": (0, 1440),
    "song_skip_rate": (0, 1),
    "weekly_songs_played": (0, 10_000),
    "weekly_unique_songs": (0, 10_000),
    "num_subscription_pauses": (0, 100),
    "num_favorite_artists": (0, 10_000),
    "num_platform_friends": (0, 100_000),
    "num_playlists_created": (0, 10_000),
    "num_shared_playlists": (0, 10_000),
    "notifications_clicked": (0, 10_000),
    # Days relative to the day the table was extracted: -30 signed up a month before.
    "signup_date": (-36_500, 0),
}

CATEGORICAL: tuple[str, ...] = (
    "location",
    "subscription_type",
    "payment_plan",
    "payment_method",
    "customer_service_inquiries",
)

NUMERIC: tuple[str, ...] = tuple(NUMERIC_RANGES)
FEATURES: tuple[str, ...] = NUMERIC + CATEGORICAL


class SchemaError(ValueError):
    """A customers table that cannot be scored, with every problem found in it."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


def validate(table: pd.DataFrame, required: tuple[str, ...] = FEATURES) -> None:
    """Raise ``SchemaError`` listing every column that is missing, empty or out of range."""
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise SchemaError([f"faltan columnas: {', '.join(missing)}"])
    if table.empty:
        raise SchemaError(["la tabla no tiene filas"])

    problems: list[str] = []
    for column in required:
        values = table[column]
        empty = int(values.isna().sum())
        if empty:
            problems.append(f"{column}: {empty} valores vacíos")
        if column not in NUMERIC_RANGES:
            continue
        if not pd.api.types.is_numeric_dtype(values):
            problems.append(f"{column}: tiene que ser un número")
            continue
        low, high = NUMERIC_RANGES[column]
        outside = int((~values.dropna().between(low, high)).sum())
        if outside:
            problems.append(f"{column}: {outside} valores fuera de {low:g} a {high:g}")
    if problems:
        raise SchemaError(problems)
