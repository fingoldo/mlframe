"""Columns the frame store already holds on the device are scanned there, whatever the tuning entry says for host columns; the verdicts equal the host scan."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _column_scan as S
from mlframe.feature_selection.filters._cuda_probe import cuda_ok

pytestmark = pytest.mark.skipif(not cuda_ok(cp), reason="no usable CUDA device")


def _columns(n=4000, k=12, seed=0):
    """Float32 columns, one with a NaN, one constant."""
    r = np.random.default_rng(seed)
    cols = [r.normal(size=n).astype(np.float32) for _ in range(k)]
    cols[2][7] = np.nan
    cols[5][:] = 3.0
    return cols


def test_resident_columns_use_the_device_scan(monkeypatch):
    """With the tuning entry on the host, resident columns still take the device scan and give the host verdicts."""
    cols = _columns()
    monkeypatch.setattr(S, "column_scan_device_chosen", lambda *a, **k: False)
    monkeypatch.setattr(S, "frame_columns", lambda cs, dt, tags, lookup_only=False, **_kwargs: [cp.asarray(np.asarray(c, dtype=dt)) for c in cs])
    calls = []
    real = S._scan_device
    monkeypatch.setattr(S, "_scan_device", lambda *a, **k: calls.append(1) or real(*a, **k))
    got = S.scan_columns(cols)
    want = S._scan_host(cols)
    assert calls
    for g, w in zip(got, want):
        np.testing.assert_array_equal(g, w)


def test_non_resident_columns_follow_the_tuning_entry(monkeypatch):
    """Columns the store does not hold stay on the host when the tuning entry says so."""
    cols = _columns()
    monkeypatch.setattr(S, "column_scan_device_chosen", lambda *a, **k: False)
    monkeypatch.setattr(S, "frame_columns", lambda *a, **k: None)
    monkeypatch.setattr(S, "_scan_device", lambda *a, **k: pytest.fail("device scan ran for host columns"))
    S.scan_columns(cols)
