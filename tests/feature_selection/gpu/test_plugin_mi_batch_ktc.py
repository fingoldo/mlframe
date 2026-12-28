"""The batched plug-in MI dispatcher asks the swept verdict: the device batch where it says so, the njit kernel otherwise, and the override wins."""

import numpy as np

from mlframe.feature_selection.filters import _hermite_fe_mi as hm
from mlframe.feature_selection.filters import _plugin_mi_batch_ktc as ktc


def _data():
    """A small float32 block with a signal column and a two-class target."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 6)).astype(np.float32)
    y = (x[:, 0] + rng.standard_normal(2000) > 0).astype(np.int64)
    return x, y


def test_work_equivalent_rows_counts_cells():
    """The sweep block holds ``_SWEEP_COLUMNS`` columns; a call maps to the row count with as many cells."""
    assert ktc.work_equivalent_rows(100_000, 128) == 100_000
    assert ktc.work_equivalent_rows(100_000, 256) == 200_000


def test_dispatch_follows_the_verdict_and_the_override(monkeypatch):
    """Device verdict: the cupy batch runs; host verdict: the njit kernel; ``MLFRAME_MI_BACKEND=njit`` skips the verdict."""
    x, y = _data()
    calls = []
    monkeypatch.setattr(hm, "_plugin_mi_classif_batch_cuda", lambda X, Y, nb, **_kwargs: calls.append("device") or np.zeros(X.shape[1]))
    monkeypatch.delenv("MLFRAME_MI_BACKEND", raising=False)
    monkeypatch.setattr(ktc, "use_device_plugin_mi_batch", lambda n, k: True)
    hm._plugin_mi_classif_batch_dispatch_uncached(x, y, 10)
    monkeypatch.setattr(ktc, "use_device_plugin_mi_batch", lambda n, k: False)
    hm._plugin_mi_classif_batch_dispatch_uncached(x, y, 10)
    monkeypatch.setenv("MLFRAME_MI_BACKEND", "njit")
    monkeypatch.setattr(ktc, "use_device_plugin_mi_batch", lambda n, k: True)
    hm._plugin_mi_classif_batch_dispatch_uncached(x, y, 10)
    assert calls == ["device"]
