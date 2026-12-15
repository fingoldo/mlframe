"""The fused cell-validity kernels agree with the cupy reduction chain on NaN, infinite, constant and offset columns."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _cell_validity_gpu as V


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_matches_the_chain(dtype) -> None:
    """The usable flags are equal, the means agree to double rounding, and the fused path is the one taken."""
    r = np.random.default_rng(0)
    x = r.normal(size=(9000, 70)).astype(dtype)
    x[5, 1] = np.nan
    x[7, 2] = np.inf
    x[:, 3] = 2.0
    x[:, 4] += 1e6
    xd = cp.asarray(x)
    assert V._fused(cp, xd, 1e-12) is not None
    usable, mean = V.cell_validity_device(cp, xd)
    assert usable.dtype == cp.bool_  # the kernel's 0 / 1 bytes are the bool flags, no cast
    fin = cp.isfinite(xd).all(axis=0)
    ref_mean = cp.mean(xd, axis=0, dtype=cp.float64)
    std = cp.sqrt(cp.var(xd, axis=0, dtype=cp.float64))
    ref = fin & cp.isfinite(std) & (std > 1e-12)
    assert bool((usable == ref).all())
    ok = cp.asnumpy(usable)
    np.testing.assert_allclose(cp.asnumpy(mean)[ok], cp.asnumpy(ref_mean)[ok], rtol=1e-12, atol=1e-12)
    again, mean2 = V.cell_validity_device(cp, xd)
    assert bool((again == usable).all()) and np.array_equal(cp.asnumpy(mean2)[ok], cp.asnumpy(mean)[ok])
