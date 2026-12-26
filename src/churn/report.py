"""Write the evaluation down: one JSON for machines and one Markdown page for people."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from churn.charts import draw_all
from churn.evaluation import AUC_MARGIN, Evaluation
from churn.metrics import Interval
from churn.scorecard import Scorecard


def write(evaluation: Evaluation, scorecard: Scorecard, folder: Path) -> None:
    draw_all(evaluation, scorecard, folder / "img")
    metrics = json.dumps(_rounded(asdict(evaluation)), indent=2, ensure_ascii=False)
    (folder / "metricas.json").write_text(metrics + "\n", encoding="utf-8")
    (folder / "evaluacion.md").write_text(render(evaluation), encoding="utf-8")


def render(evaluation: Evaluation) -> str:
    sections = [_summary, _comparison, _calibration, _money, _other_rates, _failures]
    return "\n\n".join(section(evaluation) for section in sections) + "\n"


def _summary(evaluation: Evaluation) -> str:
    chosen = evaluation.model(evaluation.chosen)
    return f"""# Evaluación

Página generada por `uv run churn reproduce`; no se edita a mano.

El modelo que se sirve es **{chosen.label.lower()}**: AUC-ROC {_interval(chosen.auc, 3)}. \
Se midió sobre {_count(evaluation.rows)} clientes, cada uno puntuado por un modelo que no lo vio. \
Los corchetes son el intervalo del 95 % (bootstrap por cliente).

**Los datos son simulados.** Estas cifras dicen lo bien que se recupera la regla con la que se \
generaron, no lo que pasaría con clientes reales (ver [la ficha](ficha-del-modelo.md))."""


def _comparison(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {'**' + m.label + '**' if m.key == evaluation.chosen else m.label} "
        f"| {_interval(m.auc, 4)} | {_number(m.auc_gap.value, 4)} | {_number(m.log_loss.value, 3)} "
        f"| {_percent(m.accuracy)} | {_percent(m.precision)} | {_percent(m.recall)} "
        f"| {_number(m.f1, 3)} | {_count(m.size_kb)} KB |"
        for m in evaluation.models
    )
    best = max(evaluation.models, key=lambda model: model.auc.value)
    gap = evaluation.model(evaluation.chosen).auc_gap
    return f"""## Comparación

![AUC de cada modelo](img/comparacion.svg)

| Modelo | AUC-ROC | Frente al mejor | Pérdida log. | Acierto | Precisión | Cobertura | F1 | Peso |
|---|---|---|---|---|---|---|---|---|
{rows}

Se elige el modelo más simple que quede a menos de {_number(AUC_MARGIN, 3)} de AUC del mejor; ese \
margen es una decisión, no un resultado. El mejor es {best.label}; diferencia del elegido, \
{_interval(gap, 4)}. Acierto, precisión, cobertura \
y F1 usan el umbral 0,5. El peso es el del modelo guardado."""


def _calibration(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {_percent(found.predicted)} | {_percent(found.observed)} | {_count(found.customers)} |"
        for found in evaluation.calibration
    )
    error = evaluation.model(evaluation.chosen).calibration_error
    return f"""## Calibración

¿Se va el 30 % de los clientes a los que el modelo les da un 30 %? La distancia media entre lo \
dicho y lo ocurrido es de {_number(100 * error, 1)} puntos.

![Calibración](img/calibracion.svg)

| Riesgo que dice | Se fueron | Clientes |
|---|---|---|
{rows}"""


def _money(evaluation: Evaluation) -> str:
    campaign = evaluation.campaign
    rows = "\n".join(
        f"| {model.label} | {_interval(model.profit_per_1000, 0)} |" for model in evaluation.models
    )
    return f"""## Cuánto se gana

Ejemplo con una llamada que cuesta {_number(campaign.contact_cost, 0)}, un cliente que vale \
{_number(campaign.customer_value, 0)} y {_percent(campaign.success_rate, 0)} de éxito al llamar. \
Compensa llamar desde un riesgo del {_percent(campaign.threshold)}.

| A quién se llama | Ganancia por cada 1.000 clientes |
|---|---|
| A todos | {_number(evaluation.call_everyone_per_1000, 0)} |
{rows}

Las tres cifras del negocio son supuestos de ejemplo. El éxito se supone igual para todos, y eso \
solo lo confirma un experimento con un grupo al que no se llame."""


def _other_rates(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {_percent(found.churn_rate, 0)} | {_percent(found.called_corrected)} "
        f"| {_percent(found.precision_corrected)} | {_number(found.profit_corrected, 0)} "
        f"| {_number(found.profit_uncorrected, 0)} |"
        for found in evaluation.rate_scenarios
    )
    return f"""## Si tu tasa de abandono es otra

En estos datos se va el {_percent(evaluation.churn_rate)}; en un negocio real se va mucha menos \
gente. Si no se le dice al modelo la tasa real (`--churn-rate`), avisa de más, y la campaña gana \
menos o pierde dinero.

| Se va | Se llama a | De ellos, se iban | Ganancia por 1.000, corrigiendo | Sin corregir |
|---|---|---|---|---|
{rows}"""


def _failures(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {s.variable} | {s.group} | {_count(s.customers)} | {_percent(s.churn_rate)} "
        f"| {_percent(s.predicted_rate)} | {_number(s.auc, 3)} | {_percent(s.missed)} "
        f"| {_percent(s.false_alarms)} |"
        for s in evaluation.segments
    )
    return f"""## Dónde falla

Con el umbral 0,5. «Se le escapan» es la parte de los que se fueron y no avisó; «falsas alarmas», \
la parte de los que se quedaron y avisó.

| Variable | Grupo | Clientes | Se van | Dice el modelo | AUC | Se le escapan | Falsas alarmas |
|---|---|---|---|---|---|---|---|
{rows}"""


def _interval(interval: Interval, digits: int) -> str:
    low, high = _number(interval.low, digits), _number(interval.high, digits)
    return f"{_number(interval.value, digits)} [{low} a {high}]"


def _number(value: float, digits: int) -> str:
    text = f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))
    return text.replace("-", "−")


def _count(value: float) -> str:
    return _number(value, 0)


def _percent(rate: float, digits: int = 1) -> str:
    return f"{_number(100 * rate, digits)} %"


def _rounded(value: object) -> object:
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(item) for item in value]
    return value
