"""The batched hinge precheck gives the same verdicts when its columns go through the card in narrow blocks (the width follows the pool room)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _columns(n=6000, k=11, seed=0):
    """Kinked and plain columns of one length, and a target that follows the kinks."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n)
    cols = []
    for j in range(k):
        x = rng.standard_normal(n)
        if j % 3 == 0:
            x = x + np.maximum(x - 0.2, 0) * 3.0 + 0.3 * y
        cols.append(x)
    return cols, y


def test_blocked_precheck_equals_the_whole_matrix_pass(monkeypatch):
    """Width 3 over 11 columns gives the verdicts of one pass over all of them."""
    import mlframe.feature_selection.filters._hinge_detect_gpu_resident_batch as B

    cols, y = _columns()
    yg = cp.asarray(y)
    args = (cp, cols, len(y), yg, (0.25, 0.5, 0.75), 0.02, 30)
    monkeypatch.setattr(B, "_precheck_block_width", lambda cp_, n, itemsize: 64)
    whole = B._blocked_precheck(*args)
    monkeypatch.setattr(B, "_precheck_block_width", lambda cp_, n, itemsize: 3)
    blocked = B._blocked_precheck(*args)
    assert whole is not None and blocked is not None
    assert whole.shape == (len(cols),)
    assert whole.any() and not whole.all()
    np.testing.assert_array_equal(whole, blocked)


def test_a_ragged_column_returns_none():
    """A column of another length leaves the batch to the per-column path."""
    import mlframe.feature_selection.filters._hinge_detect_gpu_resident_batch as B

    cols, y = _columns(k=4)
    cols[2] = cols[2][:-1]
    assert B._blocked_precheck(cp, cols, len(y), cp.asarray(y), (0.5,), 0.02, 30) is None
