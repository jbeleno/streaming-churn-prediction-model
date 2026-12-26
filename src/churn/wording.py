"""Spanish names for the variables and their groups, shared by the reports and the demo."""

from __future__ import annotations

import itertools
import math

from churn.bins import Bins, NumericBins

VARIABLES: dict[str, str] = {
    "age": "Edad",
    "weekly_hours": "Horas por semana",
    "average_session_length": "Minutos por sesión",
    "song_skip_rate": "Saltos de canción",
    "weekly_songs_played": "Canciones por semana",
    "weekly_unique_songs": "Canciones distintas",
    "num_subscription_pauses": "Pausas",
    "num_favorite_artists": "Artistas favoritos",
    "num_platform_friends": "Amigos",
    "num_playlists_created": "Listas creadas",
    "num_shared_playlists": "Listas compartidas",
    "notifications_clicked": "Avisos abiertos",
    "signup_date": "Alta (días, en negativo)",
    "location": "Estado",
    "subscription_type": "Plan",
    "payment_plan": "Periodo de pago",
    "payment_method": "Medio de pago",
    "customer_service_inquiries": "Consultas a soporte",
}

CATEGORIES: dict[str, str] = {
    "Free": "Gratis",
    "Student": "Estudiante",
    "Family": "Familiar",
    "Premium": "Premium",
    "High": "muchas",
    "Medium": "algunas",
    "Low": "pocas",
}

_PERCENTAGES = {"song_skip_rate"}
_DECIMALS = {"weekly_hours", "average_session_length"} | _PERCENTAGES


def describe_groups(variable: str, bins: Bins) -> list[str]:
    """One short phrase per group, in the order the scorecard stores them."""
    if not isinstance(bins, NumericBins):
        return [" o ".join(CATEGORIES.get(name, name) for name in group) for group in bins.groups]
    if variable in _DECIMALS:
        marks = [_mark(variable, edge) for edge in bins.edges]
        middle = [f"de {low} a {high}" for low, high in itertools.pairwise(marks)]
        return [f"menos de {marks[0]}", *middle, f"más de {marks[-1]}"]
    # Whole-number variables are cut halfway, so 2.5 separates "2 or fewer" from "3 or more".
    tops = [math.floor(edge) for edge in bins.edges]
    middle = [
        f"{low + 1}" if low + 1 == high else f"de {low + 1} a {high}"
        for low, high in itertools.pairwise(tops)
    ]
    return [f"{tops[0]} o menos", *middle, f"{tops[-1] + 1} o más"]


def _mark(variable: str, edge: float) -> str:
    if variable in _PERCENTAGES:
        return f"{edge * 100:.0f} %"
    return f"{edge:.1f}".removesuffix(".0").replace(".", ",")
