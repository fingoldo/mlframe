"""A device double column whose values are all float32 values (computed in the criterion dtype, stored widened) is copied back as float32 and widened on the host: the same array, half the bytes."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._gpu_strict_fe import residency_audit
from mlframe.feature_selection.filters._lazy_host_codes import LazyHostCodes


def test_float32_valued_doubles_cross_as_float32():
    """Equal to the dense copy (NaN and infinities included) and about four bytes a value over the bus."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000).astype(np.float32).astype(np.float64)
    x[5], x[6], x[7] = np.nan, np.inf, -0.0
    with residency_audit() as rep:
        got = LazyHostCodes(cp.asarray(x), np.float64).host()
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, x)
    assert np.signbit(got[7])
    assert sum(rep.d2h) <= 4 * x.size + 64, rep.summary()


def test_a_value_float32_cannot_hold_takes_the_double_copy():
    """One value with more precision than float32 sends the whole array as doubles; the host array is still exact."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5000, 2)).astype(np.float32).astype(np.float64)
    x[10, 1] = 1.0 + 1e-12
    got = LazyHostCodes(cp.asarray(x), np.float64).host()
    np.testing.assert_array_equal(got, x)
    assert got.shape == (5000, 2)
