"""The device MDLP root screen gives ``per_feature_edges``'s MDLP edges for every column: the columns it decides (rejected roots, collapsed-fallback edges) and the ones it leaves to the host search."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._adaptive_nbins import per_feature_edges
from mlframe.feature_selection.filters._adaptive_nbins_columns import clear_edge_memo
from mlframe.feature_selection.filters.discretization import _mdlp_edges_gpu as M
from mlframe.feature_selection.filters.discretization import _partition_edges_gpu as P

pytestmark = pytest.mark.skipif(not P.quantile_order_stats_device(np.zeros((4, 1), dtype=np.float32), 2), reason="no usable CUDA device")


def _frame(n: int, seed: int, n_classes: int) -> "tuple[np.ndarray, np.ndarray]":
    """Noise, heavy-tie, low-cardinality, 60-percent-zero, all-negative, constant and fine-grid float32 columns, one NaN and one infinity, and a target that depends on two columns."""
    rng = np.random.default_rng(seed)
    k = 40
    X = rng.standard_normal((n, k)).astype(np.float32)
    X[:, 1::7] = np.round(X[:, 1::7] * 30) / 30
    X[:, 2::7] = np.round(X[:, 2::7] * 3)
    X[:, 3::7] = np.where(rng.random((n, len(range(3, k, 7)))) < 0.6, 0.0, X[:, 3::7])
    X[:, 4::7] = -np.abs(X[:, 4::7])
    X[:, 5::11] *= 0.0
    X[:, 8::13] = np.round(X[:, 8::13] * 200) / 200
    X[17, 9] = np.nan
    X[18, 10] = np.inf
    y = rng.integers(0, n_classes, n)
    y[X[:, 0] > 1.2] = n_classes - 1
    y[X[:, 6] > 2.5] = 0
    return np.ascontiguousarray(X), y


@pytest.mark.parametrize("n,n_classes", [(30000, 2), (60001, 3), (40000, 5)])
def test_edges_and_fused_codes_equal_host(n, n_classes, monkeypatch):
    """Every column's edges equal the host search's bit for bit, most noise columns are decided by the device, and the fused codes equal the host searchsorted codes."""
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "1")
    X, y = _frame(n, 7 + n_classes, n_classes)
    clear_edge_memo()
    ref = per_feature_edges(X, y=y, method="mdlp")
    clear_edge_memo()
    screened = M.mdlp_root_screen_device(X, y, {})
    assert screened is not None
    rejected = screened[0]
    assert rejected.sum() >= X.shape[1] // 2  # the device path decided the bulk of the columns
    assert not rejected[[0, 6, 9, 10]].any()  # the signal columns and the non-finite ones are searched by the host
    clear_edge_memo()
    fused: dict = {}
    got = M.mdlp_edges_device(X, y, {}, fused)
    assert got is not None and len(got) == len(ref)
    for j, (a, b) in enumerate(zip(got, ref)):
        assert np.asarray(a).shape == np.asarray(b).shape and np.array_equal(a, b), j
    done = np.flatnonzero(fused["done"])
    assert done.size > 0
    for j in done:
        assert np.array_equal(fused["codes"][:, j], np.searchsorted(ref[j], X[:, j].astype(np.float64), side="right")), j


def test_settings_the_screen_does_not_reproduce_are_declined(monkeypatch):
    """Fast mode, the Bonferroni correction, an unknown keyword, a row count below the analytic null, a double-precision frame and a wide target go to the host search."""
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "1")
    X, y = _frame(30000, 3, 2)
    assert M.mdlp_edges_device(X, y, {"mdlp_fast_mode": True}) is None
    assert M.mdlp_edges_device(X, y, {"mdlp_bonferroni": True}) is None
    assert M.mdlp_edges_device(X, y, {"optimal_joint_plan_cache": object()}) is None
    assert M.mdlp_edges_device(X, y, {}, base="uniform") is None
    assert M.mdlp_edges_device(X.astype(np.float64), y, {}) is None
    assert M.mdlp_edges_device(X[:2000], y[:2000], {}) is None
    assert M.mdlp_edges_device(X, np.arange(X.shape[0]) % 40, {"mdlp_max_y_classes": 64}) is None


def test_switched_off_by_the_environment(monkeypatch):
    """``MLFRAME_MDLP_EDGES_DEVICE=0`` keeps the host search."""
    monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", "0")
    X, y = _frame(30000, 4, 2)
    assert M.mdlp_edges_device(X, y, {}) is None


def test_categorize_codes_equal_with_and_without_the_screen(monkeypatch):
    """The MDLP discretisation of a frame gives the same codes and bin counts through the device screen as through the host search."""
    from mlframe.feature_selection.filters._binning_spec import make_binning_spec
    from mlframe.feature_selection.filters.discretization._discretization_dataset import _discretize_with_binning

    X, y = _frame(30000, 5, 2)
    X = np.nan_to_num(X, nan=0.5, posinf=2.0)
    spec = make_binning_spec("mdlp")
    cols = [f"c{j}" for j in range(X.shape[1])]
    screened = []
    real = M.mdlp_root_screen_device

    def spy(*args, **kwargs):
        """The screen, noting how many columns it decided (``None`` when it declined)."""
        got = real(*args, **kwargs)
        screened.append(None if got is None else int(got[0].sum()))
        return got

    monkeypatch.setattr(M, "mdlp_root_screen_device", spy)
    out = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("MLFRAME_MDLP_EDGES_DEVICE", flag)
        clear_edge_memo()
        out[flag] = _discretize_with_binning(X, cols, spec, None, y, None, np.int32)
    assert len(screened) == 1 and screened[0] >= X.shape[1] // 2  # only the device run screened, and it decided most columns
    assert out["0"][1] == out["1"][1]
    assert np.array_equal(np.asarray(out["0"][0], dtype=np.int64), np.asarray(out["1"][0], dtype=np.int64))
