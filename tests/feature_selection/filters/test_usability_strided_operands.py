"""The usability helpers give the same values for a strided column of a frame matrix as for its contiguous copy (they subsample first and copy only what they keep)."""

import numpy as np

from mlframe.feature_selection.filters import _fe_usability_signal as U


def _columns(n=90000):
    """Strided views of three columns of one row-major matrix, and their contiguous copies."""
    rng = np.random.default_rng(0)
    m = rng.standard_normal((n, 6)).astype(np.float32)
    y = (m[:, 1] * m[:, 2] + 0.2 * rng.standard_normal(n)).astype(np.float32)
    strided = [m[:, j] for j in (1, 2, 4)]
    return y, strided, [np.ascontiguousarray(c) for c in strided]


def test_single_operand_corr_equal_for_strided_and_contiguous():
    """``_single_operand_usability_corr`` of a strided column equals that of its contiguous copy."""
    y, strided, flat = _columns()
    assert not strided[0].flags.c_contiguous
    assert len(strided) == len(flat) == 3
    for s, f in zip(strided, flat):
        assert U._single_operand_usability_corr(y, s) == U._single_operand_usability_corr(y, f)


def test_pair_form_corrs_equal_for_strided_and_contiguous():
    """``usability_form_corrs`` of two strided columns equals that of their contiguous copies."""
    y, strided, flat = _columns()
    assert U.usability_form_corrs(y, strided[0], strided[1]) == U.usability_form_corrs(y, flat[0], flat[1])


def test_flat_subsample_equals_ravel_then_subsample():
    """``_flat_subsample`` returns the values of the historical ravel-then-subsample pipeline, contiguous."""
    y, strided, flat = _columns()
    got = U._flat_subsample(y, strided[2])
    ref = U._subsample_for_corr(np.asarray(y, dtype=U._crit_np_dtype()).ravel(), np.asarray(flat[2], dtype=U._crit_np_dtype()).ravel())
    assert all(g.flags.c_contiguous and np.array_equal(g, r) for g, r in zip(got, ref))
