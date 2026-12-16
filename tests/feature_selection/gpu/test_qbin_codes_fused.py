"""The fused edge and search kernels give the bin codes of the cupy chain of ``_sync_free_qbin_codes`` bit for bit, and the host binner's codes.

Column shapes: continuous, low cardinality, mass points, two values, a constant, ties at the quantile edges, float32 and double, several ``nbins``, NaN (ordered last, as sort and
``searchsorted`` order it), and a negative zero.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _mi_greedy_cmi_fe_binning as B
from mlframe.feature_selection.filters import _qbin_codes_fused_gpu as F


def _columns(rng, n):
    """Named test columns."""
    base = {
        "continuous": rng.normal(size=n),
        "low_card": rng.integers(0, 4, n).astype(float),
        "mass_point": np.where(rng.random(n) < 0.6, 0.0, rng.exponential(size=n)),
        "two_values": rng.integers(0, 2, n).astype(float) * 3.5,
        "constant": np.full(n, 2.25),
        "edge_ties": np.round(rng.normal(size=n), 1),
        "neg_zero": np.where(rng.random(n) < 0.5, -0.0, rng.normal(size=n)),
        "with_nan": np.where(rng.random(n) < 0.05, np.nan, rng.normal(size=n)),
    }
    return base


def _chain(xd, nbins, monkeypatch):
    """The cupy chain's codes (the fused route switched off)."""
    with monkeypatch.context() as m:
        m.setattr(F, "qbin_codes_fused", lambda *a, **k: None)
        return B._sync_free_qbin_codes(cp, xd, nbins)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("nbins", [2, 5, 10, 20, 64])
@pytest.mark.parametrize("n", [1, 7, 5000])
def test_the_fused_codes_equal_the_chain(dtype, nbins, n, monkeypatch):
    """Every column shape, both dtypes, several bin counts and lengths: the codes are equal element for element."""
    rng = np.random.default_rng(nbins * 7 + n)
    cols = _columns(rng, n)
    assert cols
    for name, col in cols.items():
        xd = cp.asarray(col.astype(dtype))
        want = _chain(xd, nbins, monkeypatch)
        got = B._sync_free_qbin_codes(cp, xd, nbins)
        assert got.dtype == cp.int64, name
        assert cp.array_equal(got, want), name


def test_the_fused_route_runs_and_declines_other_dtypes(monkeypatch):
    """A float column takes the fused route (one call, a non-None answer); an integer column or more edges than one block holds decline to the chain."""
    calls = {"n": 0}
    real = F.qbin_codes_fused

    def _spy(*args, **kwargs):
        """Count the fused calls and their answers."""
        out = real(*args, **kwargs)
        calls["n"] += out is not None
        return out

    monkeypatch.setattr(F, "qbin_codes_fused", _spy)
    xd = cp.asarray(np.random.default_rng(0).normal(size=1000).astype(np.float32))
    B._sync_free_qbin_codes(cp, xd, 10)
    assert calls["n"] == 1
    xi = cp.arange(100, dtype=cp.int32)
    assert real(cp, xi, cp.sort(xi), 10) is None
    assert real(cp, xd, cp.sort(xd), F.MAX_EDGES) is None


@pytest.mark.parametrize("nbins", [5, 20])
def test_the_fused_codes_equal_the_host_binner(nbins):
    """A finite float32 column: the device codes equal the host ``_quantile_bin`` codes the selection was validated with."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _quantile_bin

    rng = np.random.default_rng(nbins)
    for col in (rng.normal(size=4000), np.round(rng.normal(size=4000), 1), rng.integers(0, 3, 4000).astype(float)):
        x32 = col.astype(np.float32)
        host = np.asarray(_quantile_bin(x32, nbins=nbins))
        dev = cp.asnumpy(B._sync_free_qbin_codes(cp, cp.asarray(x32), nbins))
        assert np.array_equal(dev, host)
