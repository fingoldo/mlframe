"""``finite_or_zero`` equals ``cp.nan_to_num(..., 0, 0, 0)`` for float and non-float input."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._finite_or_zero_gpu import finite_or_zero


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32])
def test_finite_or_zero_matches_nan_to_num(dtype) -> None:
    """NaN and both infinities become 0, finite values and the dtype are kept; the input is not modified."""
    x = np.array([[1.5, np.nan, np.inf], [-np.inf, 0.0, -2.25]], dtype=np.float64)
    x = x.astype(dtype) if np.dtype(dtype).kind == "f" else np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    xd = cp.asarray(x)
    got = finite_or_zero(cp, xd)
    want = cp.nan_to_num(xd, nan=0.0, posinf=0.0, neginf=0.0)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))
    np.testing.assert_array_equal(cp.asnumpy(xd), x)
