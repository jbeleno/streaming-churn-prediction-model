"""Second tab: why one customer gets that risk, and what would change it."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from churn.explain import Reason, explain
from churn.numbers import percent
from churn.schema import ID
from churn.scorecard import Scorecard
from churn.wording import VARIABLES


def show_customer(table: pd.DataFrame, scorecard: Scorecard, churn_rate: float) -> None:
    risk = pd.Series(scorecard.probability(table, churn_rate), index=table.index)
    # The score before adjusting the churn rate: moving that slider must not reorder the options.
    score = scorecard.probability(table)
    by_risk = table[ID].iloc[np.argsort(-score, kind="stable")]
    # Open on someone in doubt: at the very top every reason points the same way.
    doubtful = min(int((score > 0.9).sum()), len(table) - 1)
    chosen = st.selectbox(
        "Cliente", by_risk, index=doubtful, help="Ordenados de más a menos riesgo"
    )
    row = table[ID].eq(chosen).idxmax()
    customer = table.loc[[row]]

    st.subheader(f"{percent(risk.loc[row])} de riesgo de irse")
    st.markdown("A la derecha, lo que empuja a irse; a la izquierda, lo que empuja a quedarse.")
    reasons = explain(customer, scorecard, churn_rate)
    st.altair_chart(_reasons_chart(reasons), width="stretch")
    strongest = max(reasons, key=lambda reason: reason.weight)
    if strongest.weight > 0:
        st.markdown(
            f"Lo que más pesa: **{VARIABLES[strongest.variable].lower()}, {strongest.group}**. "
            "Si en eso fuera un cliente medio, "
            f"su riesgo sería del {percent(strongest.risk_without)}."
        )
    st.caption(
        "Las barras son el modelo mismo, no una aproximación: el riesgo sale de sumarlas. "
        "Dicen qué acompaña a la gente que se va, no qué la hace irse."
    )


def _reasons_chart(reasons: list[Reason]) -> alt.Chart:
    rows = pd.DataFrame(
        {
            "reason": [f"{VARIABLES[r.variable]}: {r.group}" for r in reasons],
            "weight": [r.weight for r in reasons],
            "without": [r.risk_without for r in reasons],
            "pushes": ["A irse" if r.weight > 0 else "A quedarse" for r in reasons],
        }
    )
    colours = alt.Scale(domain=["A irse", "A quedarse"], range=["#c8553d", "#1f7a82"])
    return (
        alt.Chart(rows)
        .mark_bar(height=16)
        .encode(
            alt.X("weight:Q", title=None, axis=alt.Axis(labels=False, ticks=False, grid=False)),
            alt.Y("reason:N", sort=None, title=None, axis=alt.Axis(labelLimit=230)),
            alt.Color("pushes:N", scale=colours, legend=None),
            [
                alt.Tooltip("reason:N", title="Motivo"),
                alt.Tooltip("without:Q", title="Riesgo sin esto", format=".0%"),
            ],
        )
        .properties(height=alt.Step(30))
    )
