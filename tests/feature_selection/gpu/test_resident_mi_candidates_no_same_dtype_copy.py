"""The resident MI candidate preparation reads a matrix that is already in the crit dtype as it is, and still casts one that is not."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


@pytest.mark.parametrize("x_is_cm", [False, True])
def test_crit_dtype_matrix_is_not_copied_and_other_types_are_cast(monkeypatch, x_is_cm):
    """A float32 matrix under the float32 crit dtype comes back as the same array with the same edges as a copy; an int32 matrix is cast to float32."""
    import cupy as cp

    from mlframe.feature_selection.filters import _hermite_fe_mi as H

    monkeypatch.setattr(H, "crit_float_dtype", lambda: cp.float32)
    rng = np.random.default_rng(41)
    host = rng.standard_normal((5000, 12)).astype(np.float32)
    X = cp.asarray(host.T.copy() if x_is_cm else host)
    got = H._resident_mi_candidates(X, 10, keep_dtype=False, relax_binning=False, x_is_cm=x_is_cm)
    assert got[0] is X, "a crit-dtype matrix must not be copied"
    ref = H._resident_mi_candidates(X.copy(), 10, keep_dtype=False, relax_binning=False, x_is_cm=x_is_cm)
    np.testing.assert_array_equal(cp.asnumpy(got[3]), cp.asnumpy(ref[3]))
    Xi = cp.asarray((host * 10).astype(np.int32).T.copy() if x_is_cm else (host * 10).astype(np.int32))
    cast = H._resident_mi_candidates(Xi, 10, keep_dtype=False, relax_binning=False, x_is_cm=x_is_cm)
    assert cast[0].dtype == cp.float32 and cast[0] is not Xi
