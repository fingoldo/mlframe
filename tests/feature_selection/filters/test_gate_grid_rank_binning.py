"""The conditional gate's tau grid bins by rank on every host below the auto-edge mark, and a rank-binning caller of the batch MI never gets the edge-binned device kernel.

The batch MI's dispatcher put a batch on its percentile-edge CUDA kernel wherever its own tuning entry (``use_device_plugin_mi_batch``) said so, whatever binning the caller asked
for: a ``rank_binning=True`` caller silently got edge-binned MI, and the tau grid (which passed ``rank_binning=False``) was edge-binned at 2000 rows on a host whose entry chose the
device, the regime where the edge binner collapses the tied zeros of a mask column and moves the chosen tau. The device kernel is replaced here by a spy that returns a sentinel,
so the tests run on any host and show which kernel answered.
"""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _hermite_fe_mi as H, _plugin_mi_batch_ktc as K
from mlframe.feature_selection.filters import _gpu_policy
from mlframe.feature_selection.filters.hermite_fe import shared as hshared
from mlframe.feature_selection.filters.hermite_fe.shared import plugin_mi_classif_batch_njit

_SENTINEL = 7.0


@pytest.fixture
def device_kernel_spy(monkeypatch):
    """The batch MI's device route switched on and its edge-binned kernel replaced by a spy returning ``_SENTINEL`` per column; yields the list of calls."""
    calls: list = []

    def _spy(X_cols, y, n_bins=20):
        """Record the call and answer with the sentinel."""
        calls.append(np.shape(X_cols))
        return np.full(np.shape(X_cols)[1], _SENTINEL)

    monkeypatch.setattr(H, "_plugin_mi_classif_batch_cuda", _spy)
    monkeypatch.setattr(K, "use_device_plugin_mi_batch", lambda n, k: True)
    monkeypatch.setattr(hshared, "CUDA_AVAILABLE", True)
    monkeypatch.setattr(_gpu_policy, "gpu_globally_disabled", lambda: False)
    monkeypatch.delenv("MLFRAME_MI_BACKEND", raising=False)
    return calls


def _mask_columns(n: int = 2000, k: int = 6, seed: int = 0) -> "tuple[np.ndarray, np.ndarray]":
    """``(X, y)``: ``k`` float32 gate-mask columns (``1[c > tau] * a``: about half exact zeros) and a 3-class target the first one drives."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, k)).astype(np.float32)
    c = rng.normal(size=(n, k)).astype(np.float32)
    X = np.ascontiguousarray(np.where(c > 0, a, 0).astype(np.float32))
    y = ((X[:, 0] > 0.3).astype(np.int64) + (X[:, 1] > 0).astype(np.int64)) % 3
    return X, y


def test_a_rank_binning_caller_never_gets_the_device_kernel(device_kernel_spy):
    """``rank_binning=True`` scores on the rank-binned host kernel even where the tuning entry puts the batch on the device; without it the device kernel answers."""
    X, y = _mask_columns()
    want = np.asarray(plugin_mi_classif_batch_njit(X, y, 12))
    with H.column_mi_memo_disabled():
        got = np.asarray(H.plugin_mi_classif_batch_dispatch(X, y, 12, rank_binning=True))
        assert device_kernel_spy == []
        edge = np.asarray(H.plugin_mi_classif_batch_dispatch(X, y, 12))
    np.testing.assert_array_equal(got, want)
    assert device_kernel_spy == [X.shape]
    np.testing.assert_array_equal(edge, np.full(X.shape[1], _SENTINEL))


def test_the_column_memo_keeps_the_binnings_apart(device_kernel_spy, monkeypatch):
    """A column scored edge-binned on the device is not served to a later rank-binning caller from the column memo."""
    X, y = _mask_columns(seed=1)
    monkeypatch.setattr(H, "_COLUMN_MI_MEMO", {})
    edge = np.asarray(H.plugin_mi_classif_batch_dispatch(X, y, 12))
    rank = np.asarray(H.plugin_mi_classif_batch_dispatch(X, y, 12, rank_binning=True))
    np.testing.assert_array_equal(edge, np.full(X.shape[1], _SENTINEL))
    np.testing.assert_array_equal(rank, np.asarray(plugin_mi_classif_batch_njit(X, y, 12)))
    assert len(device_kernel_spy) == 1


def test_the_tau_grid_below_the_edge_mark_is_rank_binned_on_every_host(device_kernel_spy, monkeypatch):
    """Below ``_GATE_AUTO_EDGE_MIN_ROWS`` the host tau grid scores rank-binned (the device-born grid's binning there), not on the edge-binned device kernel."""
    from mlframe.feature_selection.filters import _conditional_gate_fe as G

    monkeypatch.delenv("MLFRAME_FE_GATE_AUTO_EDGE", raising=False)
    X, y = _mask_columns(n=2000)
    assert X.shape[0] < G._GATE_AUTO_EDGE_MIN_ROWS
    assert G._gate_grid_rank_binning(X.shape[0]) is True
    got = np.asarray(G._gate_grid_mi(X, y, 12), dtype=np.float64)  # Intentional float64: compared with the double njit reference
    assert device_kernel_spy == []
    np.testing.assert_allclose(got, np.asarray(plugin_mi_classif_batch_njit(X, y, 12)), rtol=1e-6, atol=1e-7)


def test_from_the_edge_mark_the_tau_grid_follows_the_device_born_grid(monkeypatch):
    """From the mark the AUTO device-born grid bins by edge, so the host grid does not ask for rank; with the auto edge switched off it does at any size."""
    from mlframe.feature_selection.filters import _conditional_gate_fe as G

    monkeypatch.delenv("MLFRAME_FE_GATE_AUTO_EDGE", raising=False)
    assert G._gate_grid_rank_binning(G._GATE_AUTO_EDGE_MIN_ROWS) is False
    monkeypatch.setenv("MLFRAME_FE_GATE_AUTO_EDGE", "0")
    assert G._gate_grid_rank_binning(10 * G._GATE_AUTO_EDGE_MIN_ROWS) is True
