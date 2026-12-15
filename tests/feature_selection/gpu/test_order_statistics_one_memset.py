"""``_order_statistics_f32`` carves its three radix histograms from one zeroed buffer: the order statistics still equal a host sort's, and one zeros call is made."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _quantile_codes_gpu as mod


@pytest.mark.parametrize("cb,n,T", [(1, 1, 1), (3, 1000, 4), (17, 5000, 9), (40, 2000, 30)])
def test_order_statistics_equal_a_host_sort(cb, n, T):
    """Ties, negatives, -0.0 and +0.0: every requested rank is the host sorted value (bitwise, as the radix keys order float32)."""
    rng = np.random.default_rng(cb * 7 + n + T)
    v = rng.standard_normal((cb, n)).astype(np.float32)
    v[:, : n // 3] = np.round(v[:, : n // 3])  # ties, among them -0.0 and +0.0
    ranks = np.sort(rng.choice(n, size=min(T, n), replace=False)).astype(np.int64)
    got = cp.asnumpy(mod._order_statistics_f32(cp, cp.asarray(v), ranks))
    want = np.sort(v, axis=1)[:, ranks]
    np.testing.assert_array_equal(got, want)


def test_one_zeroed_buffer(monkeypatch):
    """The three histograms come from a single ``cupy.zeros`` call."""
    calls = []
    real = cp.zeros

    def spy(*a, **k):
        """Count the zeroed allocations."""
        calls.append(a[0] if a else k.get("shape"))
        return real(*a, **k)

    monkeypatch.setattr(cp, "zeros", spy)
    v = cp.asarray(np.random.default_rng(0).standard_normal((5, 3000)).astype(np.float32))
    mod._order_statistics_f32(cp, v, np.array([10, 1500, 2999], dtype=np.int64))
    assert len(calls) == 1
