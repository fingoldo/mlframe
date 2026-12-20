"""The fused rounding and digit kernel builds the same device cells, bit for bit, as the per-group cupy builder it replaced (and it is the one the device build runs)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_cells_device as cells
from mlframe.feature_selection.filters import _fe_frame_device_store as store

_NAMES = ["x0__round_0p1", "x1__round_0p5", "x2__round_10", "x0__round_0p001", "x1__digit_0", "x2__digit_2", "x3__digit_1", "x3__round_0p25", "x0__digit_3"]


def _frame(dtype, n: int = 5000) -> pd.DataFrame:
    """Raw columns over several magnitudes with NaN, +-inf, exact halves of the rounding steps and negative values."""
    r = np.random.default_rng(11)
    X = pd.DataFrame({f"x{j}": (r.standard_normal(n) * 10.0 ** (j - 1)).astype(dtype) for j in range(4)})
    X.iloc[::97, 0] = np.nan
    X.iloc[5, 1] = np.inf
    X.iloc[6, 2] = -np.inf
    X.iloc[7:15, 1] = np.array([0.25, 0.75, -0.25, -0.75, 1.25, 2.5, -2.5, 0.0], dtype=dtype)
    return X


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fused_elementwise_cells_equal_the_group_builder(monkeypatch, dtype):
    """Every rounding and digit column, including NaN / inf rows and ties at half a step, equals the per-group builder's."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X = _frame(dtype)
    specs = cells._specs(X, _NAMES)
    assert specs is not None and {k for _s, k, _a in specs} == {"round", "digit"}
    want = cp.full((len(X), len(specs) + 2), 7.0, dtype=dtype)  # two extra columns the builders must leave alone
    got = want.copy()
    assert cells._build_elementwise(cp, X, specs, want, dtype)
    assert cells._build_elementwise_fused(cp, X, specs, got, dtype)
    np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))
    store.clear_frame_store()


def test_the_device_build_runs_the_fused_kernel(monkeypatch):
    """``_build`` fills elementwise cells through the fused builder, not the per-group one."""
    monkeypatch.setenv("MLFRAME_FE_FRAME_STORE", "1")
    store.clear_frame_store()
    X = _frame(np.float32)
    specs = cells._specs(X, _NAMES)

    def refuse(*a, **k):
        """The per-group builder must not run."""
        raise AssertionError("per-group elementwise builder ran")

    monkeypatch.setattr(cells, "_build_elementwise", refuse)
    out = cells._build(cp, X, specs, np.float32)
    assert out is not None and out.shape == (len(X), len(specs))
    store.clear_frame_store()
