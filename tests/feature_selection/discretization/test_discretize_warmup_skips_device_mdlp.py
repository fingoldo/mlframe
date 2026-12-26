"""The discretisation warm-up is skipped when the device MDLP route bins the frame: that route does not read the edge memo the warm-up fills, so the warm-up only doubled the work."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._binning_spec import make_binning_spec
from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages import _binning as B


class _Est:
    """The attributes of an MRMR the warm-up reads."""

    binning_scheme = "mdlp"
    nbins_rule = None
    nbins_cap = 64
    quantization_nbins = 10
    quantization_method = "quantile"
    quantization_dtype = np.int32
    nan_strategy = "separate_bin"
    cache_dir = None

    def _coerce_target_dtype(self, v):
        """The target as given."""
        return np.asarray(v)


def _frame(n: int = 3000, k: int = 12) -> pd.DataFrame:
    """A float32 frame."""
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{j}" for j in range(k)])


def test_device_mdlp_takes_frame_follows_the_device_verdict(monkeypatch):
    """MDLP on a float32 frame with the device verdict: taken; the host verdict, another scheme, an edge cache or a mostly non-float32 frame: not."""
    X = _frame()
    mdlp = make_binning_spec("mdlp", None, 64, 10)
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "1")
    assert B._device_mdlp_takes_frame(mdlp, X, None)
    assert not B._device_mdlp_takes_frame(mdlp, X, "some/dir")
    assert not B._device_mdlp_takes_frame(make_binning_spec("quantile", None, 64, 10), X, None)
    assert not B._device_mdlp_takes_frame(mdlp, X.astype(np.float64), None)
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "0")
    assert not B._device_mdlp_takes_frame(mdlp, X, None)


def test_warmup_starts_only_when_the_host_route_bins(monkeypatch):
    """With the device verdict no warm-up thread is registered; with the host verdict one is."""
    X = _frame()
    y = (X["c0"].to_numpy() > 0).astype(np.int8)
    monkeypatch.setenv("MLFRAME_FE_STAGE_CONCURRENCY", "1")
    monkeypatch.setattr(B, "concurrent_entry_ok", lambda: True)
    est = _Est()
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "1")
    B.start_discretization_warmup(est, X, y)
    assert B._WARMUPS.pop(id(est), None) is None
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "0")
    B.start_discretization_warmup(est, X, y)
    entry = B._WARMUPS.pop(id(est), None)
    assert entry is not None
    entry[1].join()


def test_no_warmup_thread_on_a_layer_that_takes_one_thread_at_a_time(monkeypatch):
    """The caller's thread does not hold the guard around its kernels, so on such a layer (workqueue, OpenMP) a warm-up thread beside it aborts the process on macOS."""
    X = _frame()
    y = (X["c0"].to_numpy() > 0).astype(np.int8)
    monkeypatch.setenv("MLFRAME_FE_STAGE_CONCURRENCY", "1")
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "0")
    monkeypatch.setattr(B, "concurrent_entry_ok", lambda: False)
    est = _Est()
    B.start_discretization_warmup(est, X, y)
    assert B._WARMUPS.pop(id(est), None) is None
