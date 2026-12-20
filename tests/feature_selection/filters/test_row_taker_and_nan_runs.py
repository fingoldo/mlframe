"""The fold-row gather of the linear probes equals numpy's row index (values and C layout) on a column-major matrix and takes the parallel gather there; the vectorised NaN scan
finds a NaN at every position of a run and of a chunk, and finds none in a clean array."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_finite as F
from mlframe.feature_selection.filters import _linear_probes as LP


@pytest.mark.parametrize("order", ["F", "C"])
def test_row_taker_equals_numpy_rows(monkeypatch, order):
    """Same values and a C-contiguous result for either layout; the column-major one goes through ``take_columns``."""
    rng = np.random.default_rng(0)
    X = np.asarray(rng.standard_normal((700, 41)).astype(np.float32), order=order)
    idx = np.sort(rng.choice(700, 333, replace=False))
    calls: "list[int]" = []
    from mlframe.feature_selection.filters import _fast_host_ops as H

    real = H.take_columns

    def _spy(arr, cols, rows=None):
        """Record the gathers."""
        calls.append(1)
        return real(arr, cols, rows=rows)

    monkeypatch.setattr(H, "take_columns", _spy)
    got = LP._row_taker(X)(idx)
    np.testing.assert_array_equal(got, X[idx])
    assert got.flags.c_contiguous
    assert bool(calls) == (order == "F")


def test_cross_val_r2_unchanged_by_layout():
    """The fold R^2 of a column-major matrix equals the C-ordered matrix's exactly."""
    from sklearn.model_selection import KFold

    rng = np.random.default_rng(1)
    X = rng.standard_normal((600, 12)).astype(np.float32)
    y = (X @ rng.standard_normal(12) + 0.1 * rng.standard_normal(600)).astype(np.float32)
    splits = list(KFold(3, shuffle=True, random_state=0).split(X))
    assert LP.cross_val_r2(LP.ScaledOLS, np.asfortranarray(X), y, splits) == LP.cross_val_r2(LP.ScaledOLS, np.ascontiguousarray(X), y, splits)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nan_scan_finds_every_position(dtype):
    """A single NaN at a run start, run end, chunk boundary or the last element is found; a clean array has none."""
    m = F._NAN_SCAN_CHUNK * 2 + 777
    v = np.zeros(m, dtype=dtype)
    assert not F._flat_has_nan_njit(v)
    run = F._NAN_SCAN_RUN
    for pos in (0, run - 1, run, F._NAN_SCAN_CHUNK - 1, F._NAN_SCAN_CHUNK, F._NAN_SCAN_CHUNK + run + 3, m - 1):
        w = v.copy()
        w[pos] = np.nan
        assert F._flat_has_nan_njit(w), pos
