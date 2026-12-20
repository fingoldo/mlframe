"""The Gram matrix of the degenerate-column audit goes to the device only for a single-precision block the swept verdict sends there."""

import numpy as np

from mlframe.feature_selection.filters import _gram_ktc as g
from mlframe.feature_selection.filters import _mrmr_degenerate as deg


def test_double_precision_never_takes_the_device(monkeypatch):
    """A double-precision block stays on the host whatever the verdict says: the host won every size measured."""
    monkeypatch.delenv("MLFRAME_GRAM_DEVICE", raising=False)
    assert g.use_device_gram(1000, 1_000_000, np.float64) is False


def test_single_precision_follows_the_override_and_the_work_equivalent_size(monkeypatch):
    """The override wins; without a cache the fallback is the work-equivalent column count."""
    monkeypatch.setattr(g, "_SPEC", None)
    monkeypatch.delenv("MLFRAME_GRAM_DEVICE", raising=False)
    assert g.use_device_gram(16, 50_000, np.float32) is False
    assert g.use_device_gram(500, 100_000, np.float32) is True
    monkeypatch.setenv("MLFRAME_GRAM_DEVICE", "0")
    assert g.use_device_gram(500, 100_000, np.float32) is False


def test_gram_matrix_equals_the_host_product_on_either_side(monkeypatch):
    """Whichever side the verdict picks, the matrix is the host product (single-precision sums within tolerance)."""
    rng = np.random.default_rng(0)
    m = rng.standard_normal((40, 3000)).astype(np.float32)
    want = m @ m.T
    for side in ("0", "1"):
        monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
        monkeypatch.setenv("MLFRAME_GRAM_DEVICE", side)
        got = deg._gram_matrix(m)
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-2)
