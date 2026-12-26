"""Static charts of the evaluation report."""

from __future__ import annotations

from pathlib import Path
from textwrap import shorten

import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from churn.evaluation import Evaluation
from churn.scorecard import Scorecard
from churn.wording import VARIABLES, describe_groups

INK = "#1f2933"
MUTED = "#8a949e"
STAYS = "#2a7f86"
LEAVES = "#c8553d"

# A fixed salt and no date keep the files identical between runs with the same figures.
mpl.rcParams["svg.hashsalt"] = "churn"
_METADATA = {"Date": None}


def draw_all(evaluation: Evaluation, scorecard: Scorecard, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _save(comparison(evaluation), folder / "comparacion.svg")
    _save(calibration(evaluation), folder / "calibracion.svg")
    _save(weights(scorecard), folder / "tabla-de-puntos.svg")


def comparison(evaluation: Evaluation) -> Figure:
    """AUC of every candidate, simplest at the top."""
    figure, axes = _canvas(7.2, 2.9)
    models = evaluation.models[::-1]
    for row, model in enumerate(models):
        colour = STAYS if model.key == evaluation.chosen else MUTED
        axes.hlines(row, 0.5, model.auc.value, color=colour, linewidth=2)
        axes.plot(model.auc.value, row, "o", color=colour, markersize=8)
        axes.text(
            model.auc.value + 0.012, row, _decimal(model.auc.value, 3), va="center", color=INK
        )
    axes.set_yticks(range(len(models)), [model.label for model in models])
    axes.set_xlim(0.5, 1)
    axes.set_xlabel("AUC-ROC en clientes que el modelo no vio (0,5 es echarlo a suertes)")
    return figure


def calibration(evaluation: Evaluation) -> Figure:
    figure, axes = _canvas(4.6, 4.2)
    axes.plot([0, 100], [0, 100], color=MUTED, linewidth=1, linestyle=(0, (4, 4)))
    axes.plot(
        [100 * found.predicted for found in evaluation.calibration],
        [100 * found.observed for found in evaluation.calibration],
        "o-",
        color=STAYS,
        markersize=7,
        linewidth=2,
    )
    axes.set_xlabel("Riesgo que dice el modelo (%)")
    axes.set_ylabel("Clientes que de verdad se fueron (%)")
    axes.set_aspect("equal")
    return figure


def weights(scorecard: Scorecard) -> Figure:
    """Every group of the scorecard, to the right when it pushes towards leaving."""
    rows = [
        (shorten(f"{VARIABLES[v.name]}: {group}", 45, placeholder="…"), weight)
        for v in scorecard.variables
        for group, weight in zip(describe_groups(v.name, v.bins), v.weights, strict=True)
    ][::-1]
    figure, axes = _canvas(7.2, 0.27 * len(rows) + 0.8)
    values = [weight for _, weight in rows]
    axes.barh(
        range(len(rows)), values, height=0.62, color=[LEAVES if w > 0 else STAYS for w in values]
    )
    axes.axvline(0, color=INK, linewidth=0.8)
    axes.set_yticks(range(len(rows)), [label for label, _ in rows])
    axes.set_ylim(-0.6, len(rows) - 0.4)
    axes.set_xlabel("← se queda      puntos frente al cliente medio      se va →")
    return figure


def _canvas(width: float, height: float) -> tuple[Figure, Axes]:
    figure = Figure(figsize=(width, height), layout="constrained", facecolor="white")
    axes = figure.subplots()
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color(MUTED)
    axes.tick_params(length=0, colors=INK, labelsize=9)
    axes.xaxis.label.set_color(INK)
    axes.yaxis.label.set_color(INK)
    return figure, axes


def _decimal(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _save(figure: Figure, path: Path) -> None:
    figure.savefig(path, metadata=_METADATA)
