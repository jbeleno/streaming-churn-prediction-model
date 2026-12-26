"""The groups a variable is split into, and which one each value belongs to."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from churn.arrays import IntArray


@dataclass(frozen=True)
class NumericBins:
    """Groups separated by ``edges``; a value equal to an edge belongs to the lower one."""

    edges: tuple[float, ...]

    @property
    def count(self) -> int:
        return len(self.edges) + 1

    def assign(self, values: pd.Series) -> IntArray:
        found = np.searchsorted(self.edges, values.to_numpy(dtype=float), side="left")
        return np.asarray(found, dtype=np.int64)


@dataclass(frozen=True)
class CategoryBins:
    """Categories that behave alike share a group; one never seen in training gets -1."""

    groups: tuple[tuple[str, ...], ...]

    @property
    def count(self) -> int:
        return len(self.groups)

    def assign(self, values: pd.Series) -> IntArray:
        position = {name: i for i, group in enumerate(self.groups) for name in group}
        found = values.astype(str).map(position).fillna(-1)
        return np.asarray(found, dtype=np.int64)


type Bins = NumericBins | CategoryBins
