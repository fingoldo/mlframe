"""``column_variances`` on the device without a host stack.

Columns the frame store holds are read where they are (the binned-aggregate family's subsample frame: a 0.6 s host stack of 1000 loose columns in the 100000 x 1000 fit), and loose
columns go up straight into a device block, neighbouring rows of one float block as one copy (the retention tail's 1000 full-length columns had no device route at all).
"""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _column_scan as C
from mlframe.feature_selection.filters import _fe_frame_device_store as S


def _frame(n=4000, k=48, seed=0):
    """A float32 frame with one consolidated block."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.standard_normal((n, k)).astype(np.float32) * rng.uniform(0.1, 5.0, k).astype(np.float32), columns=[f"c{j}" for j in range(k)]
    ).copy()


@pytest.mark.parametrize("layout", ["pandas_block", "column_major"])
def test_device_variances_equal_the_host_for_both_block_layouts(layout):
    """Rows of pandas' ``(k, n)`` float block and columns of a column-major ``(n, k)`` matrix: the same variances as the host kernel (double rounding of the sums)."""
    X = _frame()
    if layout == "pandas_block":
        cols = [X[c].to_numpy() for c in X.columns]
    else:
        F = np.asfortranarray(X.to_numpy())
        cols = [F[:, j] for j in range(F.shape[1])]
    assert all(C._row_of_column_matrix(c) is not None for c in cols)
    host = C.column_variances(cols, device=False)
    dev = C.column_variances(cols, device=True)
    np.testing.assert_allclose(dev, host, rtol=1e-12)
    np.testing.assert_allclose(host, np.var(np.stack(cols).astype(np.float64), axis=1), rtol=1e-9)


def test_loose_columns_and_runs_go_up_without_a_host_stack(monkeypatch):
    """A mix of block rows (in and out of order) and loose arrays: runs of neighbouring block rows go up as one copy each, a loose column on its own, and ``np.stack`` is never called."""
    X = _frame()
    rng = np.random.default_rng(1)
    block = [X[c].to_numpy() for c in X.columns]
    cols = block[:10] + [rng.standard_normal(len(X)).astype(np.float32) for _ in range(3)] + block[30:20:-1]
    expected = C.column_variances(cols, device=False)

    def no_stack(*a, **k):
        """Fail the test: the device route must not stack on the host."""
        raise AssertionError("np.stack called on the device route")

    monkeypatch.setattr(C.np, "stack", no_stack)
    sets = []
    real_set = cp.ndarray.set

    def spy_set(self, arr, *a, **k):
        """Count the host-to-device copies and their rows."""
        sets.append(arr.shape[0] if arr.ndim == 2 else 1)
        return real_set(self, arr, *a, **k)

    monkeypatch.setattr(cp.ndarray, "set", spy_set)
    got = C.column_variances(cols, device=True)
    np.testing.assert_allclose(got, expected, rtol=1e-12)
    assert sets[0] == 10 and sum(sets) == len(cols)


def test_stored_columns_are_read_in_place(monkeypatch):
    """When the frame store holds every column the variances come from its device copies: nothing is uploaded and the host kernels do not run."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    X = _frame()
    cols = [X[c].to_numpy() for c in X.columns]
    assert S.frame_columns(cols) is not None, "the forced frame store did not take the frame's column views"
    expected = C.column_variances(cols, device=False)
    monkeypatch.setattr(C, "_loose_variances_device", lambda *a, **k: pytest.fail("loose columns uploaded although the store holds them"))
    monkeypatch.setattr(C, "_variance_rows_njit", lambda *a, **k: pytest.fail("host kernel ran although the store holds the columns"))
    got = C.column_variances(cols)
    assert np.allclose(got, expected, rtol=1e-12, atol=0), np.max(np.abs(np.asarray(got) - expected))


def test_device_scan_of_loose_columns_builds_nothing_on_the_host(monkeypatch):
    """``scan_columns`` on the device: stored loose columns are read in place, unstored ones go up as rows; ``np.stack`` (the host stack it built before the store lookup) never runs."""
    X = _frame()
    cols = [X[c].to_numpy() for c in X.columns]
    cols[3] = cols[3].copy()
    cols[3][7] = np.nan
    expected = C._scan_host(cols)

    def no_stack(*a, **k):
        """Fail the test: the device scan must not stack on the host."""
        raise AssertionError("np.stack called by the device scan")

    monkeypatch.setattr(C.np, "stack", no_stack)
    runs = [C._scan_device(cols)]  # the columns go up as rows
    if S.frame_columns(cols) is not None:  # now stored: the second scan reads them in place
        runs.append(C._scan_device(cols))
    for got in runs:
        for a, b in zip(got, expected):
            np.testing.assert_array_equal(a, b)
