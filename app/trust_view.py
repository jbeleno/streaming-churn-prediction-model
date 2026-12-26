"""Third tab: how good the model is and where it should not be used."""

import json

import streamlit as st

from churn.dataset import REPORT_DIR
from churn.numbers import number


@st.cache_data
def load_metrics() -> dict:
    return json.loads((REPORT_DIR / "metricas.json").read_text(encoding="utf-8"))


def show_trust() -> None:
    metrics = load_metrics()
    models = {model["key"]: model for model in metrics["models"]}
    model, rule = models["scorecard"], models["red_flags"]
    error = number(100 * model["calibration_error"], 1)

    st.warning(
        "**Aprendió de clientes simulados.** Sirve para ver cómo se decide una campaña; "
        "no para llamar a clientes reales sin volver a entrenarlo con los tuyos.",
        icon=":material/science:",
    )
    st.markdown(
        f"- **Ordena bien.** Entre uno que se va y uno que se queda, da más riesgo al que se va "
        f"{number(100 * model['auc']['value'], 0)} de cada 100 veces. Contar tres señales a mano "
        f"acierta {number(100 * rule['auc']['value'], 0)}.\n"
        f"- **El riesgo que dice es el que hay**, con {error} "
        "puntos de error medio.\n"
        "- **No sabe a quién convence una llamada.** Supone el mismo éxito con todos. "
        "Para saberlo, deja sin llamar a una parte al azar y compara.\n"
    )
    whole, calibration = st.columns([3, 2], gap="large")
    for column, title, name in (
        (whole, "El modelo entero", "tabla-de-puntos.svg"),
        (calibration, "Lo que dice y lo que pasó", "calibracion.svg"),
    ):
        column.subheader(title)
        column.image(str(REPORT_DIR / "img" / name), width="stretch")
