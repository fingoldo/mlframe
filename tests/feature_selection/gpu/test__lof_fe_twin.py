"""Device LOF scores match the host ``lof_scores``, including the degenerate-input NaN case."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._lof_fe import lof_scores
from mlframe.feature_selection.filters._lof_fe_twin_gpu import lof_scores_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("n,p,k", [(400, 3, 10), (1500, 4, 20)])
def test_lof_device_matches_host(n, p, k):
    """The device LOF scores match the host ``lof_scores`` to a max absolute error below 1e-4 on data with five shifted outlier rows."""
    _needs_gpu()
    rng = np.random.default_rng(n)
    X = rng.standard_normal((n, p))
    X[:5] += 8.0
    host = lof_scores(X, k=k)
    dev = lof_scores_dev(X, k=k)
    assert dev is not None
    max_err = float(np.max(np.abs(host.astype(np.float64) - dev.astype(np.float64))))
    print(f"max abs error {max_err}")
    assert max_err < 1e-4, f"max abs error {max_err}"


def test_lof_device_degenerate_is_nan():
    """The device LOF returns an all-NaN array for degenerate input (identical rows)."""
    _needs_gpu()
    out = lof_scores_dev(np.ones((2, 3)), k=5)
    assert out is not None and np.isnan(out).all()


@pytest.mark.parametrize("budget", [1000, 40000])
def test_lof_query_row_blocks_equal_unblocked(monkeypatch, budget):
    """Launching the neighbour search in several blocks of query rows gives exactly the scores of one launch."""
    _needs_gpu()
    import mlframe.feature_selection.filters._lof_fe_twin_gpu as twin

    rng = np.random.default_rng(11)
    X = rng.standard_normal((700, 3))
    X[:4] += 6.0
    whole = lof_scores_dev(X, k=12)
    monkeypatch.setattr(twin, "_PAIR_BUDGET", budget)
    blocked = lof_scores_dev(X, k=12)
    np.testing.assert_array_equal(blocked, whole)
