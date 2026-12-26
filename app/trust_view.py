"""Third tab: how good the model is and where it should not be used."""

import json

import streamlit as st
from formatting import decimal

from churn.dataset import REPORT_DIR


@st.cache_data
def load_metrics() -> dict:
    return json.loads((REPORT_DIR / "metricas.json").read_text(encoding="utf-8"))


def show_trust() -> None:
    metrics = load_metrics()
    models = {model["key"]: model for model in metrics["models"]}
    model, rule = models["scorecard"], models["red_flags"]
    error = decimal(100 * model["calibration_error"], 1)

    st.warning(
        "**Aprendió de clientes simulados.** Sirve para ver cómo se decide una campaña; "
        "no para llamar a clientes reales sin volver a entrenarlo con los tuyos.",
        icon=":material/science:",
    )
    st.markdown(
        f"- **Ordena bien.** Entre uno que se va y uno que se queda, da más riesgo al que se va "
        f"{decimal(100 * model['auc']['value'], 0)} de cada 100 veces. Contar tres señales a mano "
        f"acierta {decimal(100 * rule['auc']['value'], 0)}.\n"
        f"- **El riesgo que dice es el que hay**, con {error} "
        "puntos de error medio.\n"
        "- **No sabe a quién convence una llamada.** Supone el mismo éxito con todos. "
        "Para saberlo, deja sin llamar a una parte al azar y compara.\n"
    )
    for name, caption in (
        ("calibracion.svg", "Riesgo que dice el modelo y clientes que se fueron"),
        ("tabla-de-puntos.svg", "El modelo entero: esto es todo lo que hace"),
    ):
        st.image(str(REPORT_DIR / "img" / name), caption=caption)
