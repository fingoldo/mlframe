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


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mu_dtype", [np.float32, np.float64])
def test_chunk_finish_matches_reference_finish_and_mean_type(monkeypatch, dtype, mu_dtype):
    """The single chunk-folding finish gives the reference (reduction + elementwise) |corr| over many chunks, and double means read directly agree with a host-side narrowing cast."""
    from mlframe.feature_selection.filters import _abs_corr_tiled_gpu as act

    rng = np.random.default_rng(7)
    n, m = 9000, 70
    x = (rng.standard_normal((n, m)) + 3.0).astype(dtype)
    x[:, 5] = 1.5
    y = (x[:, 0].astype(np.float64) * 0.3 + rng.standard_normal(n)).astype(dtype)
    yc = cp.asarray(y - y.mean())
    syy = (yc.astype(cp.float64) ** 2).sum()
    cand = cp.asarray(x)
    mu64 = cp.asarray(x.astype(np.float64).mean(axis=0))
    mu = mu64.astype(mu_dtype)
    got = cp.asnumpy(act.abs_corr_tiled(cp, cand, yc, mu, syy, rows_per_chunk=1024))
    monkeypatch.setenv("MLFRAME_ABS_CORR_CHUNK_FINISH", "0")
    ref = cp.asnumpy(act.abs_corr_tiled(cp, cand, yc, mu, syy, rows_per_chunk=1024))
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)
    assert got[5] == -1.0
    narrowed = cp.asnumpy(act.abs_corr_tiled(cp, cand, yc, mu64.astype(dtype), syy, rows_per_chunk=1024))
    if mu_dtype == np.float64:
        np.testing.assert_array_equal(cp.asnumpy(act.abs_corr_tiled(cp, cand, yc, mu64, syy, rows_per_chunk=1024)), narrowed)


def test_chunk_finish_takes_neither_the_zero_fill_nor_the_reference_finish(monkeypatch):
    """The default path allocates the partials without a zero fill and never builds the reduction + elementwise reference finish."""
    from mlframe.feature_selection.filters import _abs_corr_tiled_gpu as act

    rng = np.random.default_rng(3)
    cand = cp.asarray(rng.standard_normal((4000, 40)).astype(np.float32))
    yc = cp.asarray(rng.standard_normal(4000).astype(np.float32))
    mu = cand.astype(cp.float64).mean(axis=0)
    syy = (yc.astype(cp.float64) ** 2).sum()
    ref = cp.asnumpy(act.abs_corr_tiled(cp, cand, yc, mu, syy, rows_per_chunk=512))
    real_zeros = cp.zeros
    zeros_calls = []

    def _counting_zeros(*a, **k):
        """``cp.zeros`` that records each call."""
        zeros_calls.append(a)
        return real_zeros(*a, **k)

    def _no_reference(*_a, **_k):
        """The reference finish must not be reached on the default path."""
        raise AssertionError("reference finish used")

    monkeypatch.setattr(cp, "zeros", _counting_zeros)
    monkeypatch.setattr(act, "_finish_kernel", _no_reference)
    got = cp.asnumpy(act.abs_corr_tiled(cp, cand, yc, mu, syy, rows_per_chunk=512))
    assert not zeros_calls
    np.testing.assert_array_equal(got, ref)
