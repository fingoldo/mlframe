"""Regression tests for small votenrank fixes: geometric mean zero-weight columns, force_backend validation, nonzero threshold."""

import numpy as np
import pandas as pd
import pytest

from mlframe.votenrank import Leaderboard
from mlframe.votenrank.confidence_gated_blend import confidence_gated_blend
from mlframe.votenrank.constrained_weight_blend import constrained_weight_blend


def test_geometric_mean_ignores_zero_weight_column():
    """A non-positive cell in a zero-weight column must not make the geometric mean raise."""
    table = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 1.0, 4.0], "AX": [0.0, -1.0, 0.0]}, index=["m1", "m2", "m3"])
    lb = Leaderboard(table, weights={"a": 1, "b": 1, "AX": 0})
    ranking = lb.mean_ranking("geometric")
    assert len(ranking) == 3
    assert ranking.index[0] == "m3"


def test_confidence_gated_blend_rejects_unknown_backend():
    """A typo in force_backend raises instead of silently running numpy."""
    x = np.linspace(0, 1, 10)
    with pytest.raises(ValueError, match="force_backend"):
        confidence_gated_blend(x, x, x, 0.5, 0.5, force_backend="njit_paralel")


def test_constrained_blend_nonzero_ignores_numerical_dust():
    """A useless model keeps a ~1e-17 weight after SLSQP; it must not count as selected."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=300)
    preds = [y + rng.normal(scale=0.1, size=300), rng.normal(size=300) * 5]
    res = constrained_weight_blend(preds, y, lambda p, t: float(np.mean((p - t) ** 2)), max_nonzero_weights=None)
    assert float(res["weights"].sum()) == pytest.approx(1.0)
    assert res["n_nonzero"] == int(np.sum(res["weights"] > 1e-8))
