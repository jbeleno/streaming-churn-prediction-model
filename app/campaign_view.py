"""First tab: the figures of the business, the decision and the list to download."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from formatting import money

from churn.campaign import Campaign, call_list
from churn.explain import warning_signs
from churn.numbers import number, percent
from churn.schema import ID
from churn.scorecard import Scorecard


def show_campaign(table: pd.DataFrame, scorecard: Scorecard) -> float:
    """Draw the tab and return the churn rate chosen, which the other tab needs."""
    # The answer goes first so that a phone shows it before the figures it depends on.
    answer, figures = st.columns([5, 2], gap="large")
    with figures:
        campaign, churn_rate = _ask(scorecard)
    ranked = call_list(table, scorecard, campaign, churn_rate)
    ranked["reasons"] = warning_signs(ranked, scorecard)
    called = ranked[ranked["call"]]

    with answer.container(key="answer"):
        _show_decision(ranked, called, campaign)
    if not called.empty:
        _show_list(called)
    return churn_rate


def _ask(scorecard: Scorecard) -> tuple[Campaign, float]:
    defaults = Campaign()
    cost = st.number_input("Cuesta cada llamada ($)", 0.5, 1000.0, defaults.contact_cost, 0.5, "%g")
    value = st.number_input(
        "Deja un cliente que se queda ($)", 1.0, 100_000.0, defaults.customer_value, 5.0, "%g"
    )
    success = st.slider(
        "De 100 que se iban, se quedan si llamas", 1, 100, round(100 * defaults.success_rate)
    )
    rate = st.slider(
        "De 100 clientes tuyos, se van",
        1,
        99,
        round(100 * scorecard.churn_rate),
        help="En los datos de ejemplo se va la mitad. En un negocio real suele ser mucho menos, "
        "y el riesgo de cada cliente se ajusta a tu cifra.",
    )
    return Campaign(cost, value, success / 100), rate / 100


def _show_decision(ranked: pd.DataFrame, called: pd.DataFrame, campaign: Campaign) -> None:
    if called.empty:
        st.subheader("Con estas cifras no compensa llamar a nadie")
        reason = (
            "Cada llamada cuesta más de lo que deja, aunque el cliente fuera a irse seguro."
            if campaign.threshold >= 1
            else f"Una llamada solo se paga desde un riesgo del **{percent(campaign.threshold)}**, "
            "y ningún cliente llega."
        )
        st.markdown(f"{reason} Baja el coste, o sube el valor o el éxito de la llamada.")
        return
    everyone = ranked["expected_profit"].sum()
    st.subheader(f"Llama a {number(len(called))} de {number(len(ranked))} clientes")
    st.markdown(
        f"Ganancia esperada: **{money(called['expected_profit'].sum())}**. "
        f"Llamando a todos, {money(everyone)}. "
        f"Compensa llamar desde un riesgo del {percent(campaign.threshold)}."
    )
    st.altair_chart(_profit_curve(ranked, len(called)), width="stretch")


def _profit_curve(ranked: pd.DataFrame, best: int) -> alt.LayerChart:
    """Accumulated profit when customers are called from highest to lowest risk."""
    curve = pd.DataFrame(
        {
            "calls": np.arange(len(ranked) + 1),
            "profit": np.concatenate([[0.0], ranked["expected_profit"].cumsum()]),
        }
    )
    # Large tables draw the same line with a few hundred points.
    shown = curve.iloc[np.unique(np.linspace(0, len(ranked), 300, dtype=int))]
    spanish = alt.Axis(labelExpr="replace(format(datum.value, ',.0f'), /,/g, '.')", grid=False)
    x = alt.X("calls:Q", title="Llamadas, de más a menos riesgo", axis=spanish)
    y = alt.Y("profit:Q", title="Ganancia esperada ($)", axis=spanish)
    line = alt.Chart(shown).mark_line(strokeWidth=2.5, color="#1f7a82").encode(x, y)
    peak = alt.Chart(curve.iloc[[best]])
    dot = peak.mark_point(size=110, filled=True, color="#c8553d", opacity=1).encode(x, y)
    label = peak.mark_text(dy=-16, fontSize=13, fontWeight="bold", color="#c8553d").encode(
        x, y, text=alt.value(f"Para aquí: {number(best)}")
    )
    top = 1.2 * curve["profit"].max()
    bottom = min(0.0, 1.1 * curve["profit"].min())
    domain = alt.Scale(domain=[bottom, top], nice=False)
    chart = alt.layer(line, dot, label).encode(alt.Y(scale=domain))
    return chart.properties(height=260, background="transparent")


def _show_list(called: pd.DataFrame) -> None:
    view = called[[ID, "churn_probability", "reasons", "expected_profit"]]
    shown = view.head(200).assign(
        **{ID: view[ID].astype(str)}, churn_probability=100 * view["churn_probability"]
    )
    st.dataframe(
        shown.style.format({"expected_profit": lambda profit: f"${number(profit, 2)}"}),
        hide_index=True,
        column_config={
            ID: st.column_config.Column("Cliente", width="small"),
            "churn_probability": st.column_config.ProgressColumn(
                "Riesgo", format="%.0f %%", min_value=0, max_value=100, width="small"
            ),
            "expected_profit": st.column_config.Column("Ganancia", width="small"),
            "reasons": st.column_config.TextColumn("Por qué", width=560),
        },
    )
    if len(view) > 200:
        st.caption(f"Se ven los 200 primeros; el CSV lleva los {number(len(view))}.")
    st.download_button(
        "Descargar la lista de llamadas",
        view.to_csv(index=False),
        "llamadas.csv",
        "text/csv",
        type="primary",
        icon=":material/download:",
        on_click="ignore",
    )
