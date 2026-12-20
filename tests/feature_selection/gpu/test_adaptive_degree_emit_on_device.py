"""The adaptive-degree emission builds the winning orthogonal-polynomial columns on the device: the params equal the host fit's, the values equal the host values and the replay of those params up to
the criterion dtype for all eight bases, and the wired emission takes the device route instead of the per-column host build."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_adaptive_degree_fe as A
from mlframe.feature_selection.filters._orthogonal_adaptive_degree_device import adaptive_degree_emit_on_device
from mlframe.feature_selection.filters._orthogonal_shared import fit_axis_column
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _evaluate_basis_column

_BASES = ("hermite", "legendre", "chebyshev", "laguerre", "fourier", "rbf", "sigmoid", "pade")


def _frame(n: int = 20000, k: int = 32) -> pd.DataFrame:
    """Shifted, scaled Gaussian columns; every fourth has a far spike cluster (a heavy tail) and every third some missing values."""
    rng = np.random.default_rng(1)
    cols = {}
    for i in range(k):
        x = rng.standard_normal(n) * (1 + i) + i
        if i % 4 == 0:
            x[rng.choice(n, 20, replace=False)] = 1000.0 * (1 + i)
        if i % 3 == 0:
            x[rng.choice(n, 15, replace=False)] = np.nan
        cols[f"c{i}"] = x.astype(np.float32)
    return pd.DataFrame(cols)


def test_device_emission_matches_the_host_fit_and_its_replay(monkeypatch):
    """Params, values and the replay of the params agree with the host build for all eight bases, heavy-tailed and mean-filled columns included."""
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    X = _frame()
    items = [(f"{c}__{_BASES[i % 8]}{1 + i % 6}", c, _BASES[i % 8], 1 + i % 6) for i, c in enumerate(X.columns)]
    out = adaptive_degree_emit_on_device(X, items)
    assert out is not None and set(out) == {it[0] for it in items}
    clipped = 0
    for name, src, basis, deg in items:
        vals, params = out[name]
        x = fit_axis_column(X, src)
        host_vals, host_params = _evaluate_basis_column(x, basis, deg, return_params=True)
        assert params.keys() == host_params.keys(), name
        clipped += "clip" in params
        for key in host_params:
            np.testing.assert_allclose(
                np.asarray(params[key], dtype=float), np.asarray(host_params[key], dtype=float), rtol=1e-5, atol=1e-6, err_msg=f"{name} {key}"
            )
        scale = max(1.0, float(np.abs(host_vals).max()))
        assert float(np.abs(vals - host_vals).max()) / scale < 1e-5, name
        replay = _evaluate_basis_column(x, basis, deg, preprocess_params=params)
        assert float(np.abs(vals - replay).max()) / scale < 1e-5, name
    assert clipped >= 3  # the heavy-tailed columns took the robust fit


def test_emission_takes_the_device_route(monkeypatch):
    """With the device chosen, no emitted column is fitted on the host; the recipes still carry the params."""
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    rng = np.random.default_rng(0)
    n = 20000
    X = pd.DataFrame(rng.standard_normal((n, 5)).astype(np.float32), columns=[f"x{i}" for i in range(5)])
    y = ((X["x0"] ** 2 + X["x1"] ** 3 + 0.3 * rng.standard_normal(n)) > 1.2).astype(np.int64).to_numpy()
    host_fits = []
    real = A._evaluate_basis_column

    def counting(*a, **k):
        """Record the host params fits, then run the real evaluation."""
        if k.get("return_params"):
            host_fits.append(a[1:3])
        return real(*a, **k)

    monkeypatch.setattr(A, "_evaluate_basis_column", counting)
    out, meta = A.generate_adaptive_degree_basis_features(X, y, basis="hermite", min_uplift=1.0)
    assert meta, "the frame must emit at least one column for the check to mean anything"
    assert host_fits == []
    assert all(isinstance(info.get("preprocess_params"), dict) for info in meta.values())
    assert list(out.columns) == list(meta)
