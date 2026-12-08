"""Fit-time guards of the small torch regressors: non-finite targets are refused and the caller's torch RNG state survives ``fit``."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from mlframe.training.neural.field_grouped_mlp import FieldGroupedMLPRegressor
from mlframe.training.neural.tabular_1dcnn import Tabular1DCNNRegressor
from mlframe.training.neural.trunk_residual_mlp import TrunkResidualMLPRegressor


def _make(which: int):
    """One tiny regressor instance: 0 trunk, 1 field-grouped, 2 1D-CNN."""
    if which == 0:
        return TrunkResidualMLPRegressor(n_epochs=2)
    if which == 1:
        return FieldGroupedMLPRegressor({"a": [0, 1], "b": [2, 3]}, n_epochs=2)
    return Tabular1DCNNRegressor(n_epochs=2)


def _data():
    """Small finite regression problem."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(32, 4)).astype(np.float32)
    return X, rng.normal(size=32).astype(np.float32)


@pytest.mark.parametrize("which", [0, 1, 2])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_target_is_refused(which, bad):
    """A single NaN/inf in ``y`` raises instead of silently producing NaN weights."""
    X, y = _data()
    y[3] = bad
    with pytest.raises(ValueError, match="y contains NaN or inf"):
        _make(which).fit(X, y)


@pytest.mark.parametrize("which", [0, 1, 2])
def test_fit_restores_global_torch_rng(which):
    """``fit`` seeds torch globally for itself but leaves the caller's RNG stream where it was."""
    X, y = _data()
    torch.manual_seed(123)
    expected = torch.rand(3)
    torch.manual_seed(123)
    _make(which).fit(X, y)
    assert torch.equal(torch.rand(3), expected)
