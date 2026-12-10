"""The scoring frame of the numeric decomposition is one column-major matrix: the same columns and values as the two generator frames, read by the scorer without a copy."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _numeric_decompose_fe as nd
from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype


def _frame(n=5000, seed=0):
    """Numeric columns with NaN, infinities, negatives and large values."""
    r = np.random.default_rng(seed)
    a = r.normal(0, 50, n)
    a[::37] = np.nan
    b = r.exponential(3.0, n)
    b[::101] = np.inf
    c = -r.uniform(0, 1e4, n)
    return pd.DataFrame({"a": a, "b": b, "c": c})


def test_block_frame_equals_the_generator_frames():
    """Same names, order and values (in the scorer's dtype) as ``concat([rounding, digits])``."""
    X = _frame()
    sub = ["a", "b", "c"]
    prec, digs = (1, 0.1, 0.01, 0.001), (0, 1, 2)
    old = pd.concat([nd.generate_rounding_features(X, num_cols=sub, precisions=prec), nd.generate_digit_features(X, num_cols=sub, digit_positions=digs)], axis=1)
    new = nd._decompose_block_frame(X, sub, prec, digs)
    assert list(new.columns) == list(old.columns)
    dt = _crit_np_dtype()
    np.testing.assert_array_equal(new.to_numpy(dtype=dt), old.to_numpy(dtype=dt))


def test_scorer_read_is_the_matrix_itself():
    """``to_numpy`` in the criterion dtype returns the backing column-major matrix (no interleave copy)."""
    X = _frame()
    new = nd._decompose_block_frame(X, ["a", "b"], (1, 0.1), (0, 1))
    arr = new.to_numpy(dtype=_crit_np_dtype())
    again = new.to_numpy(dtype=_crit_np_dtype())
    assert arr.flags.f_contiguous and np.shares_memory(arr, again)


def test_no_columns_gives_none():
    """No source column: nothing to score."""
    assert nd._decompose_block_frame(_frame(), [], (1,), (0,)) is None


def test_device_block_equals_the_host_fill_and_runs_on_the_device(monkeypatch):
    """With the frame store on, the block is built on the device (the host fill does not run) and equals the host fill bit for bit, NaN and infinities included."""
    import pytest

    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _fe_frame_device_store as store

    X = _frame(seed=3)
    sub, prec, digs = ["a", "b", "c"], (1, 0.1, 0.01, 0.001), (0, 1, 2)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "0")
    host = nd._decompose_block_frame(X, sub, prec, digs)
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    calls = []
    real = nd.apply_rounding
    monkeypatch.setattr(nd, "apply_rounding", lambda *a, **k: calls.append(1) or real(*a, **k))
    dev = nd._decompose_block_frame(X, sub, prec, digs)
    store.clear_frame_store()
    assert not calls, "the host fill ran"
    assert list(dev.columns) == list(host.columns)
    dt = _crit_np_dtype()
    got = dev.to_numpy(dtype=dt)
    assert got.flags.f_contiguous
    np.testing.assert_array_equal(got, host.to_numpy(dtype=dt))
    del cp
