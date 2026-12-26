"""Where the data lives, and the fingerprint of the files the results were made with."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from churn.schema import FEATURES, TARGET, SchemaError, validate

ROOT = Path(__file__).resolve().parents[2]
TRAIN_CSV = ROOT / "data" / "train.csv"
TEST_CSV = ROOT / "data" / "test.csv"
SCORECARD_JSON = ROOT / "models" / "scorecard.json"
REPORT_DIR = ROOT / "docs"

SHA256: dict[str, str] = {
    "train.csv": "7e42a360049dff3f4679985f58c48760721939339a3eb544003b1397162ab135",
    "test.csv": "63b24333d451365e4589be9672661758e486a80a2d5631d302a447a5855617df",
}


def fingerprint(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def is_original(path: Path) -> bool:
    """Whether the file is byte for byte the one behind the published figures."""
    return SHA256.get(path.name) == fingerprint(path)


def load_labelled(path: Path = TRAIN_CSV) -> tuple[pd.DataFrame, pd.Series[int]]:
    """Read a table with outcomes and return (features, churned)."""
    table = pd.read_csv(path)
    validate(table, (*FEATURES, TARGET))
    outcomes = table[TARGET]
    if not outcomes.isin([0, 1]).all() or outcomes.nunique() != 2:
        raise SchemaError([f"{TARGET}: tiene que haber 0 y 1, y nada más"])
    return table[list(FEATURES)], outcomes.astype(int)
