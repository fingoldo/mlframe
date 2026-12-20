"""The diff-basis cells are scored on the device: the same cells as the host enumeration, the params of the host fit, MI equal to the host batch MI of the
host cells, the same winners from ``generate_diff_basis_features``, and winner values that are the replay of their recipe params."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orthogonal_diff_basis_fe as D
from mlframe.feature_selection.filters._orthogonal_diff_basis_device import diff_basis_cells_on_device


def _frame(n: int = 20000):
    """Correlated source pairs whose difference carries the signal; one source has a far spike cluster (a heavy-tailed difference) and missing values."""
    rng = np.random.default_rng(3)
    base = rng.standard_normal((n, 4))
    cols = {}
    for i in range(4):
        cols[f"a{i}"] = base[:, i] + 0.3 * rng.standard_normal(n)
        cols[f"b{i}"] = base[:, i] + 0.3 * rng.standard_normal(n)
    cols["a0"][rng.choice(n, 20, replace=False)] = 500.0
    cols["b1"][rng.choice(n, 25, replace=False)] = np.nan
    X = pd.DataFrame({k: v.astype(np.float32) for k, v in cols.items()})
    d = np.nan_to_num(X["a2"].to_numpy() - X["b2"].to_numpy())
    y = ((d**2 + 0.2 * rng.standard_normal(n)) > 0.25).astype(np.int64)
    return X, y


@pytest.mark.parametrize("basis", ["hermite", "legendre", "laguerre"])
def test_device_cells_match_the_host_cells(monkeypatch, basis):
    """Same (pair, degree) cells in the same order, params equal to the host fit's, MI equal to the host MI of the host cells."""
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    X, y = _frame()
    pairs = [(f"a{i}", f"b{i}") for i in range(4)]
    out = diff_basis_cells_on_device(X, pairs, (1, 2, 3), basis, y, 10)
    assert out is not None
    cols, meta, mi = out
    host_cols, host_vals, host_meta = D._enumerate_diff_cells(X, pairs, (1, 2, 3), basis, np.float64)
    assert cols == host_cols
    clipped = 0
    for (a, b, d, pp), (ha, hb, hd, hpp) in zip(meta, host_meta):
        assert (a, b, d) == (ha, hb, hd)
        assert pp.keys() == hpp.keys()
        clipped += "clip" in pp
        for key in hpp:
            assert pp[key] == pytest.approx(hpp[key], rel=1e-4, abs=1e-5), (a, b, d, key)
    if basis == "hermite":
        assert clipped >= 1  # the spiked pair took the robust fit
    host_mi = D._mi_classif_batch(np.column_stack(host_vals).astype(np.float32), y, nbins=10)
    np.testing.assert_allclose(mi, host_mi, rtol=0, atol=2e-3)


def test_generate_takes_the_device_route_and_emits_the_replay(monkeypatch):
    """With the device chosen no pair is fitted on the host, the winners are the host winners, and each winner's values are the replay of its params."""
    X, y = _frame()
    pairs = [(f"a{i}", f"b{i}") for i in range(4)]
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "0")
    host_out, host_meta = D.generate_diff_basis_features(X, y, pairs=pairs, degrees=(1, 2, 3), min_uplift=1.0, min_abs_mi_frac=0.0)
    monkeypatch.setenv("MLFRAME_BASIS_CELLS_DEVICE", "1")
    calls = []
    real = D._enumerate_diff_cells
    monkeypatch.setattr(D, "_enumerate_diff_cells", lambda *a, **k: calls.append(1) or real(*a, **k))
    out, meta = D.generate_diff_basis_features(X, y, pairs=pairs, degrees=(1, 2, 3), min_uplift=1.0, min_abs_mi_frac=0.0)
    assert calls == []
    assert meta and list(meta) == list(host_meta)
    for name, info in meta.items():
        replay = D._apply_orth_diff_basis(
            type("R", (), {"name": name, "src_names": [info["col_a"], info["col_b"]], "extra": {**info, "preprocess_params": info["basis_params"]}})(), X
        )
        np.testing.assert_allclose(out[name].to_numpy(), replay, rtol=0, atol=1e-9)
        np.testing.assert_allclose(out[name].to_numpy(), host_out[name].to_numpy(), rtol=1e-4, atol=1e-4)
