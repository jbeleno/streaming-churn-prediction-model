"""Split each variable into the few groups where churn actually changes.

A one-variable decision tree finds the cuts, so they must be learned inside every
training partition: cuts chosen on all the rows would leak the outcomes being tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from churn.bins import Bins, CategoryBins, NumericBins


def learn_bins(values: pd.Series, churned: pd.Series, min_gain: float) -> Bins | None:
    """Return the groups of one variable, or ``None`` when none of them earns ``min_gain``."""
    if pd.api.types.is_numeric_dtype(values):
        edges = _cuts(values, churned, min_gain)
        return NumericBins(tuple(edges)) if edges else None

    names = values.astype(str)
    ranked = churned.groupby(names).mean().sort_values().index
    position = {str(name): float(i) for i, name in enumerate(ranked)}
    edges = _cuts(names.map(position).astype(float), churned, min_gain)
    if not edges:
        return None
    group_of = np.searchsorted(edges, list(position.values()))
    return CategoryBins(
        tuple(
            tuple(name for name, group in zip(position, group_of, strict=True) if group == wanted)
            for wanted in range(len(edges) + 1)
        )
    )


def _cuts(values: pd.Series, churned: pd.Series, min_gain: float) -> list[float]:
    tree = DecisionTreeClassifier(
        max_leaf_nodes=8, min_samples_leaf=0.02, ccp_alpha=min_gain, random_state=0
    ).fit(values.to_frame(), churned)
    is_split = tree.tree_.feature >= 0
    return sorted(round(float(cut), 4) for cut in tree.tree_.threshold[is_split])
