"""Device |Spearman| of the operand pairs matches the host duplicate-operand check (double argsort and corrcoef) for two seeds; the max abs error is printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

import mlframe.feature_selection.filters._fe_auto_escalation_corr_twin_gpu as twin


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _host_abs_rank_corr(a, b):
    """The host check: ranks by double argsort of the jointly finite rows, then ``|corrcoef|``; NaN where the host would skip the pair."""
    a = np.asarray(a, dtype=np.float64)  # Intentional float64: host reference values
    b = np.asarray(b, dtype=np.float64)  # Intentional float64: host reference values
    ok = np.isfinite(a) & np.isfinite(b)
    ra = np.argsort(np.argsort(a[ok], kind="stable"), kind="stable").astype(np.float64)  # Intentional float64: host reference values
    rb = np.argsort(np.argsort(b[ok], kind="stable"), kind="stable").astype(np.float64)  # Intentional float64: host reference values
    if float(np.std(ra)) <= 0.0 or float(np.std(rb)) <= 0.0:
        return np.nan
    return abs(float(np.corrcoef(ra, rb)[0, 1]))


def _pairs(seed, n=800):
    """Continuous operand pairs: a monotone copy, an anti-correlated copy, an independent pair and a pair with missing rows."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b_mono = np.exp(a) + 0.01 * rng.normal(size=n)
    b_anti = -a + 0.05 * rng.normal(size=n)
    c = rng.normal(size=n)
    d = rng.normal(size=n)
    d[rng.random(n) < 0.1] = np.nan
    e = rng.gamma(2.0, size=n)
    return [(a, b_mono), (a, b_anti), (a, c), (d, c), (e, a)]


@pytest.mark.parametrize("real", ["double", "float"])
@pytest.mark.parametrize("seed", [0, 1])
def test_abs_rank_corr_device_matches_host(seed, real):
    """Device absolute rank correlation for duplicated operand pairs matches the host reference within 1e-9 for double or 1e-5 otherwise."""
    _needs_gpu()
    pairs = _pairs(seed)
    dev = twin.duplicate_operand_rank_corr_dev(pairs, real=real)
    assert dev is not None
    host = np.array([_host_abs_rank_corr(a, b) for a, b in pairs])
    err = float(np.max(np.abs(dev - host)))
    print(f"fe_auto_escalation corr twin seed={seed} real={real} max abs err={err:.3e}")
    assert err < (1e-9 if real == "double" else 1e-5)


def test_returns_none_without_cuda(monkeypatch):
    """duplicate_operand_rank_corr_dev returns None when cuda_available_for_run is patched to report no CUDA."""
    monkeypatch.setattr(twin, "cuda_available_for_run", lambda: False)
    assert twin.duplicate_operand_rank_corr_dev(_pairs(0)) is None
