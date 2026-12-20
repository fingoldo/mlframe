"""The device fit-entry finiteness scans agree with the host loops they replace."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")


def _cuda_usable() -> bool:
    """Whether a CUDA device is visible to cupy."""
    try:
        return int(cp.cuda.runtime.getDeviceCount()) > 0
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cuda_usable(), reason="no CUDA device")

from mlframe.feature_selection.filters._fit_entry_finite_device import inf_and_finite_columns_device, nonfinite_masks_device


def _frame(dtype, n=20000, k=64):
    """A frame with NaN, +/-inf and (for float64) values past the float32 range in a few columns."""
    rng = np.random.default_rng(3)
    a = rng.standard_normal((n, k)).astype(dtype)
    a[rng.integers(0, n, 30), 3] = np.nan
    a[5, 7] = np.inf
    a[9, 11] = -np.inf
    if dtype == np.float64:
        a[13, 17] = 1e300  # finite in float64, inf once cast to float32
        a[14, 19] = np.finfo(np.float32).max * (1 + 1e-9)  # rounds back to float32 max: finite after the cast
    return pd.DataFrame(a, columns=[f"c{j}" for j in range(k)])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nonfinite_masks_match_host(dtype):
    """The device masks equal the host cast-then-isfinite masks, column set included."""
    X = _frame(dtype)
    names = list(X.columns)
    dev = nonfinite_masks_device(X, names, np.float32)
    assert dev is not None, "the device route must run on a frame of a million cells"
    host = {}
    for c in names:
        m = ~np.isfinite(np.asarray(X[c].to_numpy(), dtype=np.float32))
        if m.any():
            host[c] = m
    assert dev.keys() == host.keys()
    for c in host:
        np.testing.assert_array_equal(dev[c], host[c])


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_has_inf_matches_host(dtype):
    """The device inf flags equal the host per-column np.isinf(...).any()."""
    X = _frame(dtype)
    names = list(X.columns)
    got = inf_and_finite_columns_device(X, names)
    assert got is not None
    dev = got[0]
    want = np.array([bool(np.isinf(X[c].to_numpy()).any()) for c in names])
    assert np.array_equal(dev, want), [n for n, d, w in zip(names, dev, want) if d != w]


def test_small_or_mixed_frame_takes_host_route():
    """A frame under a million cells, or with mixed dtypes, is left to the host loop."""
    X = _frame(np.float32, n=100)
    assert nonfinite_masks_device(X, list(X.columns), np.float32) is None
    Y = _frame(np.float32)
    Y["c0"] = Y["c0"].astype(np.float64)
    assert inf_and_finite_columns_device(Y, list(Y.columns)) is None


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_device_finite_flags_match_host_and_feed_the_honest_pass(monkeypatch, dtype):
    """``inf_and_finite_columns_device`` gives the host inf and all-finite flags; inside a fit, the fit-entry check records the finite ones and ``columns_all_finite`` over the
    same frame reads no matrix."""
    from mlframe.feature_selection.filters import _fast_host_finite, _fast_host_ops, _fit_finite_memo
    from mlframe.feature_selection.filters._fe_frame_ops import _pandas_column_array
    from mlframe.feature_selection.filters._mrmr_validate_transform import _check_input_columns

    X = _frame(dtype)
    names = list(X.columns)
    got = inf_and_finite_columns_device(X, names)
    assert got is not None
    assert np.array_equal(got[0], [bool(np.isinf(X[c].to_numpy()).any()) for c in names])
    assert np.array_equal(got[1], [bool(np.isfinite(X[c].to_numpy()).all()) for c in names])
    Y = X.drop(columns=["c7", "c11"])  # no inf: the check passes and records every column
    from mlframe.feature_selection.filters import _fit_entry_finite_device

    def _no_host(*_a, **_k):
        """The host route of the inf check, which records flags too: the test is about the device route's."""
        raise AssertionError("the inf check left the device route")

    _fit_finite_memo.begin_fit()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(_fit_entry_finite_device, "finite_frame_columns", _no_host)
            _check_input_columns(Y)

        def _boom(*_a, **_k):
            """A rescan of the frame matrix."""
            raise AssertionError("the frame matrix was scanned again")

        monkeypatch.setattr(_fast_host_finite, "_finite_columns_rowmajor_at_branchfree", _boom)
        monkeypatch.setattr(_fast_host_finite, "_finite_columns_colmajor_at", _boom)
        arrays = [_pandas_column_array(Y, c) for c in Y.columns]
        flags = _fast_host_ops.columns_all_finite(arrays)
        assert flags.tolist() == [bool(np.isfinite(a).all()) for a in arrays]
    finally:
        _fit_finite_memo.end_fit()
