"""The whole experiment in one call: data, comparison, final model and report."""

from __future__ import annotations

import logging
from importlib.metadata import version
from pathlib import Path

from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from churn import report
from churn.campaign import Campaign
from churn.candidates import SEED, SERVED, candidates
from churn.dataset import fingerprint, is_original, load_labelled
from churn.estimators import ScorecardClassifier
from churn.evaluation import evaluate
from churn.validation import tune

log = logging.getLogger(__name__)


def reproduce(
    train_csv: Path, output: Path, threads: int, campaign: Campaign, sample: int | None = None
) -> None:
    """Write ``models/scorecard.json`` and the report under ``output``."""
    original = is_original(train_csv)
    if not original:
        log.warning("%s no son los datos publicados: las cifras cambiarán", train_csv)
    table, churned = load_labelled(train_csv)
    if sample is not None and sample < len(table):
        table, _, churned, _ = train_test_split(
            table, churned, train_size=sample, stratify=churned, random_state=SEED
        )

    with threadpool_limits(threads):
        contenders = candidates(threads)
        evaluation = evaluate(contenders, table, churned, campaign)
        if evaluation.chosen != SERVED:
            log.warning("salió elegido %s, pero solo se puede servir %s", evaluation.chosen, SERVED)
        served = next(candidate for candidate in contenders if candidate.key == SERVED)
        model, settings = tune(served, table, churned)

    assert isinstance(model, ScorecardClassifier)
    scorecard = model.scorecard_
    scorecard.origin.update(
        data_sha256=fingerprint(train_csv),
        rows=len(table),
        settings=settings,
        scikit_learn=version("scikit-learn"),
    )
    scorecard.save(output / "models" / "scorecard.json")
    report.write(evaluation, scorecard, output / "docs", simulated=original)
    log.info("escrito %s", output / "docs" / "evaluacion.md")
