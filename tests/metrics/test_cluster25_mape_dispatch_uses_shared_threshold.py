"""25-F66: the MAPE kernel dispatch switches to the parallel kernel at the shared reduction threshold, not a private 500k."""

import numpy as np

from mlframe.metrics import _core_precision_mape as m
from mlframe.metrics._numba_params import _PARALLEL_REDUCTION_THRESHOLD


def _calls(n, monkeypatch):
    """Which kernel (seq or par) runs for ``n`` rows."""
    seen = []
    monkeypatch.setattr(m, "_max_abs_pct_error_kernel", lambda a, b: seen.append("seq") or (0.0, 0, 0))
    monkeypatch.setattr(m, "_max_abs_pct_error_kernel_par", lambda a, b, t: seen.append("par") or (0.0, 0, 0))
    y = np.ones(n)
    m.maximum_absolute_percentage_error(y, y)
    return seen


def test_dispatch_flips_at_the_shared_threshold(monkeypatch):
    """One row below the threshold runs serial, at the threshold runs parallel."""
    assert _calls(_PARALLEL_REDUCTION_THRESHOLD - 1, monkeypatch) == ["seq"]
    assert _calls(_PARALLEL_REDUCTION_THRESHOLD, monkeypatch) == ["par"]
