"""``_quantile_bin_batched`` of the three-gate scorer returns the batched codes as they are when every column is finite, and still routes non-finite columns through the per-column binner."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters import _orthogonal_three_gate_cmi as T  # the module that defines ``_quantile_bin_batched`` and resolves ``_quantile_bin``
from mlframe.feature_selection.filters._orthogonal_shared import quantile_bin_batched


def test_all_finite_matrix_is_the_batched_codes(monkeypatch):
    """No per-column call, and the codes equal ``quantile_bin_batched``'s."""
    rng = np.random.default_rng(0)
    m = rng.standard_normal((3000, 40)).astype(np.float32)
    calls = []
    monkeypatch.setattr(T, "_quantile_bin", lambda *a, **k: calls.append(1))
    got = T._quantile_bin_batched(m, 10, dtype=np.uint8)
    assert calls == [] and got.dtype == np.uint8
    np.testing.assert_array_equal(got, quantile_bin_batched(m, 10, np.uint8))


def test_non_finite_column_takes_the_per_column_binner():
    """A column with NaN is coded by ``_quantile_bin``; the finite columns keep their batched codes."""
    rng = np.random.default_rng(1)
    m = rng.standard_normal((3000, 6)).astype(np.float32)
    m[::5, 2] = np.nan
    got = T._quantile_bin_batched(m, 10, dtype=np.int64)
    finite = [0, 1, 3, 4, 5]
    np.testing.assert_array_equal(got[:, finite], quantile_bin_batched(m[:, finite], 10, np.int64))
    np.testing.assert_array_equal(got[:, 2], T._quantile_bin(m[:, 2].astype(np.float64), nbins=10))
