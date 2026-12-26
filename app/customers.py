"""Which customers the demo works with: the sample of the repository or an uploaded CSV."""

from typing import IO

import pandas as pd
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from churn.dataset import SCORECARD_JSON, TEST_CSV
from churn.reading import read_customers
from churn.schema import ID, SchemaError, validate
from churn.scorecard import Scorecard
from churn.wording import VARIABLES

SAMPLE_SIZE = 1000


@st.cache_resource
def load_scorecard() -> Scorecard:
    return Scorecard.load(SCORECARD_JSON)


@st.cache_data
def load_sample() -> pd.DataFrame:
    return pd.read_csv(TEST_CSV, nrows=SAMPLE_SIZE)


def read_upload(file: IO[bytes], scorecard: Scorecard) -> pd.DataFrame:
    """Read an uploaded CSV; raise ``SchemaError`` when it cannot be scored."""
    table = read_customers(file)
    if ID not in table:
        table.insert(0, ID, range(1, len(table) + 1))
    validate(table, (ID, *scorecard.inputs))
    return table


def choose_customers(scorecard: Scorecard, place: DeltaGenerator) -> pd.DataFrame | None:
    """Return the customers to score, or ``None`` when the uploaded file is not valid."""
    with place.popover("Usar mis propios clientes", icon=":material/upload:"):
        st.markdown(
            "Sube un CSV con una fila por cliente y estas columnas (las demás se ignoran). "
            "Se procesa en este ordenador y no se guarda."
        )
        st.markdown("\n".join(f"- `{name}`: {VARIABLES[name]}" for name in scorecard.inputs))
        st.download_button(
            "Descargar un CSV de ejemplo",
            load_sample().head(20).to_csv(index=False),
            "clientes-ejemplo.csv",
            "text/csv",
            on_click="ignore",
        )
        file = st.file_uploader("CSV de clientes", type="csv")
    if file is None:
        return load_sample()
    try:
        return read_upload(file, scorecard)
    except SchemaError as error:
        problems = "\n".join(f"- {problem}" for problem in error.problems)
        st.error(
            f"No se puede usar **{file.name}**:\n{problems}\n\n"
            "Corrígelo y súbelo otra vez, o quítalo para volver a los clientes de ejemplo."
        )
        return None
