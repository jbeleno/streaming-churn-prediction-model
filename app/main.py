"""Demo: whom to call before they leave, and what the campaign is worth."""

from pathlib import Path

import streamlit as st
from campaign_view import show_campaign
from customer_view import show_customer
from customers import choose_customers, load_scorecard
from trust_view import show_trust

st.set_page_config(page_title="A quién llamar", page_icon=":material/call:", layout="wide")

st.html(Path(__file__).with_name("style.css"))

heading, source = st.columns([5, 2], gap="large", vertical_alignment="bottom")
heading.title("¿A quién llamar antes de que se vaya?")
heading.markdown(
    "Pon tus cifras y sale la lista de llamadas que compensan. "
    "Los clientes del ejemplo son simulados."
)

scorecard = load_scorecard()
with source:
    table = choose_customers(scorecard)
if table is not None:
    calls, person, trust = st.tabs(["Lista de llamadas", "Un cliente", "¿Me puedo fiar?"])
    with calls:
        churn_rate = show_campaign(table, scorecard)
    with person:
        show_customer(table, scorecard, churn_rate)
    with trust:
        show_trust()
