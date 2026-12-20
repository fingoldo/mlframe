"""The compiled moment and standardisation passes of the linear probes give numpy's values bit for bit, and the retention gate's sample matrix is the one the pandas route built."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _linear_probes as lp


def _design(shape, dtype, seed=0):
    """A float design of ``shape`` with spread-out columns, a NaN, an infinity and a constant column."""
    rng = np.random.default_rng(seed)
    X = (rng.standard_normal(shape) * rng.uniform(0.1, 50.0, shape[1]) + rng.uniform(-5, 5, shape[1])).astype(dtype)
    X[3, 1] = np.nan
    X[5, 2] = np.inf
    X[:, 4] = 2.5
    return X


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: both dtypes the compiled passes read
@pytest.mark.parametrize("shape", [(1333, 64), (300, 1000), (20000, 7)])
def test_compiled_moments_equal_numpys_bit_for_bit(shape, dtype, monkeypatch):
    """``_standardise_fit`` on a C-contiguous design runs the compiled pass and returns numpy's mean and scale exactly (NaN and infinity columns included)."""
    X = _design(shape, dtype)
    calls = []
    real = lp._column_mean_var_rowmajor
    monkeypatch.setattr(lp, "_column_mean_var_rowmajor", lambda *a: (calls.append(1), real(*a))[1])
    mean, scale = lp._standardise_fit(X)
    assert calls, "the compiled moment pass did not run"
    A = np.asarray(X, dtype=np.float64)  # Intentional float64: the reference is numpy's double design
    ref_mean, ref_var = A.mean(axis=0), A.var(axis=0)
    eps = np.finfo(np.float64).eps  # Intentional float64: the reference's own constant test
    ref_scale = np.where(ref_var <= A.shape[0] * eps * ref_var + (A.shape[0] * ref_mean * eps) ** 2, 1.0, np.sqrt(ref_var))
    np.testing.assert_array_equal(mean, ref_mean)
    np.testing.assert_array_equal(scale, ref_scale)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])  # Intentional float64: both dtypes the compiled passes read
def test_compiled_standardisation_equals_numpys_bit_for_bit(dtype, monkeypatch):
    """``_standardise`` takes the compiled pass for a large C-contiguous design and numpy's for the rest, with the same values either way."""
    X = _design((2000, 300), dtype)
    mean, scale = lp._standardise_fit(X)
    calls = []
    real = lp._standardised_rowmajor
    monkeypatch.setattr(lp, "_standardised_rowmajor", lambda *a: (calls.append(1), real(*a))[1])
    got = lp._standardise(X, mean, scale)
    assert calls, "the compiled standardisation did not run"
    ref = (np.asarray(X, dtype=np.float64) - mean) / scale  # Intentional float64: the reference is numpy's double design
    np.testing.assert_array_equal(got, ref)
    calls.clear()
    np.testing.assert_array_equal(lp._standardise(np.asfortranarray(X), mean, scale), ref)  # a column-major design keeps numpy's route
    assert not calls


def test_probe_fits_agree_with_the_numpy_route(monkeypatch):
    """OLS, ridge and logistic probes predict the same with the compiled passes as with numpy's operations (the compiled route switched off)."""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((3000, 40)).astype(np.float32)
    y = X[:, 0] * 2 - X[:, 3] + rng.standard_normal(3000).astype(np.float32) * 0.1
    yc = (y > 0).astype(int)
    fast = (lp.ScaledOLS().fit(X, y).predict(X), lp.ScaledRidge(1.0).fit(X, y).predict(X), lp.ScaledLogistic().fit(X, yc).predict_proba(X))
    monkeypatch.setattr(lp, "_compiled_design", lambda A: False)
    slow = (lp.ScaledOLS().fit(X, y).predict(X), lp.ScaledRidge(1.0).fit(X, y).predict(X), lp.ScaledLogistic().fit(X, yc).predict_proba(X))
    for a, b in zip(fast, slow):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)


def _old_gate_matrix(X, names, rows):
    """The sample matrix the gate built before: the pandas row pick, ``to_numpy`` in the criterion dtype and ``nan_to_num``."""
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    sub = X if rows is None else X.iloc[rows]
    return np.nan_to_num(sub[names].to_numpy(dtype=_crit_np_dtype()), nan=0.0, posinf=0.0, neginf=0.0)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("picked", [False, True])
def test_gate_sample_matrix_is_the_pandas_routes(mixed, picked, monkeypatch):
    """``_gate_sample_matrix`` reads the frame through ``columns_at_rows`` and returns the values of the pandas route, C-contiguous, without touching the frame."""
    from mlframe.feature_selection.filters import _fast_host_ops
    from mlframe.feature_selection.filters._fe_pure_form_retention import _gate_sample_matrix

    rng = np.random.default_rng(1)
    m = rng.standard_normal((5000, 30)).astype(np.float32)
    m[7, 3] = np.nan
    m[9, 4] = -np.inf
    X = pd.DataFrame(m, columns=[f"c{i}" for i in range(30)])
    if mixed:
        X["i"] = rng.integers(0, 9, 5000)
        X["b"] = rng.integers(0, 2, 5000).astype(bool)
        X["d"] = rng.standard_normal(5000)
    names = [c for c in X.columns if c != "c5"]
    rows = np.sort(rng.choice(5000, 2000, replace=False)) if picked else None
    before = X.to_numpy(dtype=np.float64, copy=True)  # Intentional float64: an exact image of every column (bool and int ones included)
    calls = []
    real = _fast_host_ops.columns_at_rows
    monkeypatch.setattr(_fast_host_ops, "columns_at_rows", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    got = _gate_sample_matrix(X, names, rows)
    assert calls, "the frame was not read through columns_at_rows"
    assert got.flags.c_contiguous
    np.testing.assert_array_equal(got, _old_gate_matrix(X, names, rows))
    np.testing.assert_array_equal(X.to_numpy(dtype=np.float64), before)  # Intentional float64: the same exact image
