"""The fused basis preprocess centres a large-offset column before narrowing it to the criterion dtype.

A column near 1e10 with unit spread lost its spread in float32 (the step there is about 1e3), so the standardised output collapsed toward zero
(audit PARG3-2, wave 3). The float32 default is kept; only the centring moved to float64.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

try:
    _HAS_DEVICE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:  # pragma: no cover
    _HAS_DEVICE = False

pytestmark = pytest.mark.skipif(not _HAS_DEVICE, reason="needs a CUDA device")


def test_hermite_preprocess_keeps_the_spread_of_a_large_offset_column():
    """The standardised output of 1e10 + N(0,1) matches the float64 host standardisation, not a collapsed column."""
    from mlframe.feature_selection.filters import _gpu_resident_basis as gb

    rng = np.random.default_rng(0)
    M = 1e10 + rng.normal(size=(2000, 2))
    out = cp.asnumpy(gb._gpu_basis_preprocess_nonrobust_fused(cp, cp.asarray(M), "hermite"))
    expected = (M - M.mean(axis=0)) / M.std(axis=0)
    assert out.std(axis=0) == pytest.approx([1.0, 1.0], rel=1e-2)
    np.testing.assert_allclose(out, expected, atol=2e-2)


def test_robust_preprocess_is_shift_invariant_for_a_large_offset():
    """Shifting a column by 1e10 leaves the robust-preprocess output unchanged, as it does on the host."""
    from mlframe.feature_selection.filters import _gpu_resident_basis as gb

    rng = np.random.default_rng(1)
    base = rng.normal(size=(2000, 2))
    out_base = cp.asnumpy(gb._gpu_basis_preprocess_robust_fused(cp, cp.asarray(base), "hermite"))
    out_shift = cp.asnumpy(gb._gpu_basis_preprocess_robust_fused(cp, cp.asarray(base + 1e10), "hermite"))
    np.testing.assert_allclose(out_shift, out_base, atol=2e-2)


def test_centred_block_equals_the_double_chain_for_both_input_types():
    """The one-launch centring of a block with a large offset equals the double-precision subtract-then-narrow chain for float32 and float64 input, to the rounding of the
    double column mean (its summation order is the fused moments pass's, one ulp of 1e6 apart from cupy's) plus one float32 rounding of the centred value."""
    import cupy as cp
    import numpy as np

    from mlframe.feature_selection.filters import _gpu_resident_basis as B

    rng = np.random.default_rng(0)
    for dt in (np.float32, np.float64):
        m = cp.asarray((rng.standard_normal((3000, 7)) * 3 + 1e6).astype(dt))
        m64 = cp.asarray(m, dtype=cp.float64)
        want = cp.asnumpy((m64 - m64.mean(axis=0)).astype(cp.float32)).astype(np.float64)
        got = B._centred_block(cp, m, np.float32)
        assert got.dtype == cp.float32 and got.flags.c_contiguous
        tol = 2 * np.spacing(np.float64(1e6 + 50)) + np.spacing(np.abs(want).astype(np.float32)).astype(np.float64)
        assert bool((np.abs(cp.asnumpy(got).astype(np.float64) - want) <= tol).all())
        assert np.allclose(cp.asnumpy(got).std(axis=0), 3.0, rtol=0.1)  # the spread survives the narrowing (a float32 subtraction at 1e6 rounds it to 0.0625 steps)
