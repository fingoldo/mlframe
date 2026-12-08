"""The fused four-leg product of the quadruplet family equals the numpy chain it replaces."""

import numpy as np
import pytest


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_product_equals_numpy_chain_with_non_finite_legs(dtype):
    """Overflow, NaN and infinite legs clean to zero exactly as ``nan_to_num`` of the product does."""
    from mlframe.feature_selection.filters._orthogonal_quadruplet_fe import _product4_clean

    rng = np.random.default_rng(1)
    a, b, c, d = [(rng.standard_normal(20000) * 1e10).astype(dtype) for _ in range(4)]
    a[::50] = np.nan
    b[::70] = np.inf
    c[::90] = -np.inf
    d[::110] = 0
    with np.errstate(all="ignore"):
        want = np.nan_to_num(a * b * c * d, nan=0.0, posinf=0.0, neginf=0.0)
        got = _product4_clean(a, b, c, d)
    assert got.dtype == want.dtype
    assert np.array_equal(got, want)
