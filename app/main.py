"""Demo: whom to call before they leave, and what the campaign is worth."""

import streamlit as st
from campaign_view import show_campaign
from customer_view import show_customer
from customers import choose_customers, load_scorecard
from trust_view import show_trust

st.set_page_config(page_title="A quién llamar", page_icon=":material/call:", layout="centered")

# Streamlit leaves a blank band on top that pushes the answer off a phone screen.
st.html("<style>.stMainBlockContainer { padding-top: 3.5rem }</style>")

st.title("¿A quién llamar antes de que se vaya?")
st.markdown(
    "Pon lo que cuesta una llamada y lo que deja un cliente. El modelo calcula quién está por "
    "cancelar y arma la lista de llamadas que compensan. Los clientes del ejemplo son simulados."
)

scorecard = load_scorecard()
table = choose_customers(scorecard)
if table is not None:
    calls, person, trust = st.tabs(["Lista de llamadas", "Un cliente", "¿Me puedo fiar?"])
    with calls:
        churn_rate = show_campaign(table, scorecard)
    with person:
        show_customer(table, scorecard, churn_rate)
    with trust:
        show_trust()
