"""Write the evaluation down: one JSON for machines and one Markdown page for people."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from churn.candidates import SERVED
from churn.charts import draw_all
from churn.evaluation import AUC_MARGIN, Evaluation
from churn.metrics import Interval
from churn.numbers import number, percent
from churn.scorecard import Scorecard

_NOT_SERVED = """**No es el que se guarda.** La demo y la terminal solo saben usar otro, {}, y es \
el que queda en `models/`: sus cifras están en la tabla."""

_SIMULATED = """**Los datos son simulados.** Estas cifras dicen lo bien que se recupera la regla \
con la que se generaron, no lo que pasaría con clientes reales \
(ver [la ficha](ficha-del-modelo.md))."""


def write(evaluation: Evaluation, scorecard: Scorecard, folder: Path, *, simulated: bool) -> None:
    draw_all(evaluation, scorecard, folder / "img")
    metrics = json.dumps(_rounded(asdict(evaluation)), indent=2, ensure_ascii=False)
    (folder / "metricas.json").write_text(metrics + "\n", encoding="utf-8")
    (folder / "evaluacion.md").write_text(render(evaluation, simulated=simulated), encoding="utf-8")


def render(evaluation: Evaluation, *, simulated: bool) -> str:
    warnings = []
    if evaluation.chosen != SERVED:
        warnings.append(_NOT_SERVED.format(evaluation.model(SERVED).label.lower()))
    if simulated:
        warnings.append(_SIMULATED)
    sections = [_comparison, _calibration, _money, _other_rates, _failures]
    text = [_summary(evaluation), *warnings, *(section(evaluation) for section in sections)]
    return "\n\n".join(text) + "\n"


def _summary(evaluation: Evaluation) -> str:
    chosen = evaluation.model(evaluation.chosen)
    return f"""# Evaluación

Página generada por `uv run churn reproduce`; no se edita a mano.

El modelo elegido es **{chosen.label.lower()}**: AUC-ROC {_interval(chosen.auc, 3)}. \
Se midió sobre {number(evaluation.rows)} clientes, cada uno puntuado por un modelo que no lo vio. \
Los corchetes son el intervalo del 95 % (bootstrap por cliente)."""


def _comparison(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {'**' + m.label + '**' if m.key == evaluation.chosen else m.label} "
        f"| {_interval(m.auc, 4)} | {number(m.auc_gap.value, 4)} | {number(m.log_loss.value, 3)} "
        f"| {percent(m.accuracy, 1)} | {percent(m.precision, 1)} | {percent(m.recall, 1)} "
        f"| {number(m.f1, 3)} | {number(m.size_kb)} KB |"
        for m in evaluation.models
    )
    best = max(evaluation.models, key=lambda model: model.auc.value)
    gap = evaluation.model(evaluation.chosen).auc_gap
    return f"""## Comparación

![AUC de cada modelo](img/comparacion.svg)

| Modelo | AUC-ROC | Frente al mejor | Pérdida log. | Acierto | Precisión | Cobertura | F1 | Peso |
|---|---|---|---|---|---|---|---|---|
{rows}

Se elige el modelo más simple que quede a menos de {number(AUC_MARGIN, 3)} de AUC del mejor; ese \
margen es una decisión, no un resultado. El mejor es {best.label}; diferencia del elegido, \
{_interval(gap, 4)}. Acierto, precisión, cobertura \
y F1 usan el umbral 0,5. El peso es el del modelo guardado."""


def _calibration(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {percent(found.predicted, 1)} | {percent(found.observed, 1)} "
        f"| {number(found.customers)} |"
        for found in evaluation.calibration
    )
    error = evaluation.model(evaluation.chosen).calibration_error
    return f"""## Calibración

¿Se va el 30 % de los clientes a los que el modelo les da un 30 %? La distancia media entre lo \
dicho y lo ocurrido es de {number(100 * error, 1)} puntos.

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

Ejemplo con una llamada que cuesta {number(campaign.contact_cost, 0)}, un cliente que vale \
{number(campaign.customer_value, 0)} y {percent(campaign.success_rate, 0)} de éxito al llamar. \
Compensa llamar desde un riesgo del {percent(campaign.threshold, 1)}.

| A quién se llama | Ganancia por cada 1.000 clientes |
|---|---|
| A todos | {number(evaluation.call_everyone_per_1000, 0)} |
{rows}

Las tres cifras del negocio son supuestos de ejemplo. El éxito se supone igual para todos, y eso \
solo lo confirma un experimento con un grupo al que no se llame."""


def _other_rates(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {percent(found.churn_rate, 0)} | {percent(found.called_corrected, 1)} "
        f"| {_or_nobody(found.precision_corrected)} | {number(found.profit_corrected, 0)} "
        f"| {number(found.profit_uncorrected, 0)} |"
        for found in evaluation.rate_scenarios
    )
    return f"""## Si tu tasa de abandono es otra

En estos datos se va el {percent(evaluation.churn_rate, 1)}; en un negocio real se va mucha menos \
gente. Si no se le dice al modelo la tasa real (`--churn-rate`), avisa de más, y la campaña gana \
menos o pierde dinero.

| Se va | Se llama a | De ellos, se iban | Ganancia por 1.000, corrigiendo | Sin corregir |
|---|---|---|---|---|
{rows}"""


def _or_nobody(share: float | None) -> str:
    return "nadie" if share is None else percent(share, 1)


def _failures(evaluation: Evaluation) -> str:
    rows = "\n".join(
        f"| {s.variable} | {s.group} | {number(s.customers)} | {percent(s.churn_rate, 1)} "
        f"| {percent(s.predicted_rate, 1)} | {number(s.auc, 3)} | {percent(s.missed, 1)} "
        f"| {percent(s.false_alarms, 1)} |"
        for s in evaluation.segments
    )
    return f"""## Dónde falla

Con el umbral 0,5. «Se le escapan» es la parte de los que se fueron y no avisó; «falsas alarmas», \
la parte de los que se quedaron y avisó.

| Variable | Grupo | Clientes | Se van | Dice el modelo | AUC | Se le escapan | Falsas alarmas |
|---|---|---|---|---|---|---|---|
{rows}"""


def _interval(interval: Interval, digits: int) -> str:
    low, high = number(interval.low, digits), number(interval.high, digits)
    return f"{number(interval.value, digits)} [{low} a {high}]"


def _rounded(value: object) -> object:
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_rounded(item) for item in value]
    return value
