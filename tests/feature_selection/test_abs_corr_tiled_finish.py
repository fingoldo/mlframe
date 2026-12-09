"""``abs_corr_tiled`` finishes on the device for a float and for a 0-d device ``syy`` alike, and matches numpy."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._abs_corr_tiled_gpu import abs_corr_tiled


@pytest.mark.parametrize("device_syy", [False, True])
def test_matches_numpy_with_float_and_device_scalar_syy(device_syy):
    """|corr| per column agrees with numpy; a constant column is -1.0; the launch does not raise for a device scalar."""
    rng = np.random.default_rng(1)
    n, m = 5000, 40
    x = rng.standard_normal((n, m)).astype(np.float64)
    x[:, 3] = 2.0
    y = x[:, 0] * 0.5 + rng.standard_normal(n)
    mu = x.mean(axis=0)
    yc = y - y.mean()
    syy = float(yc @ yc)
    out = abs_corr_tiled(cp, cp.asarray(x), cp.asarray(yc), cp.asarray(mu), cp.asarray(syy) if device_syy else syy)
    got = cp.asnumpy(out)
    ref = np.abs(np.array([np.corrcoef(x[:, j], y)[0, 1] if j != 3 else -1.0 for j in range(m)]))
    ref[3] = -1.0
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-10)
