"""The device block of the (category x numeric) OOF residual fit gives the host fit's residuals, lookups and global means (NaNs, rare categories, an empty fold's worth of unseen cells)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("cupy")

from mlframe.feature_selection.filters._cat_num_interaction_gpu import prepare_columns
from mlframe.feature_selection.filters._count_freq_interaction_fe import cat_num_interaction_with_recipes


def _frame(n=3000, seed=0):
    """Two categories (one with rare levels), three numeric columns (one with NaN, one float64)."""
    rng = np.random.default_rng(seed)
    cat_a = rng.integers(0, 6, n).astype(str)
    cat_b = np.where(rng.uniform(size=n) < 0.002, "rare", rng.integers(0, 12, n).astype(str))
    n0 = rng.standard_normal(n).astype(np.float32)
    n1 = rng.standard_normal(n).astype(np.float32) * 5
    n1[::11] = np.nan
    n2 = rng.standard_normal(n)
    return pd.DataFrame({"a": cat_a, "b": cat_b, "n0": n0, "n1": n1, "n2": n2}), rng.integers(0, 2, n)


def test_device_block_equals_host_per_pair(monkeypatch):
    """Residual columns and recipe lookups equal across the two backends."""
    X, y = _frame()
    out = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("MLFRAME_CAT_NUM_DEVICE", mode)
        Xa, appended, recipes = cat_num_interaction_with_recipes(X, y, cat_cols=["a", "b"], num_cols=["n0", "n1", "n2"])
        out[mode] = (Xa, appended, recipes)
    host, dev = out["0"], out["1"]
    assert host[1] == dev[1]
    for c in host[1]:
        assert np.allclose(host[0][c].to_numpy(dtype=np.float64), dev[0][c].to_numpy(dtype=np.float64), rtol=1e-5, atol=1e-6), c
    for rh, rd in zip(host[2], dev[2]):
        lh, ld = rh.extra["lookup"], rd.extra["lookup"]
        assert lh.keys() == ld.keys()
        assert lh and all(abs(lh[k] - ld[k]) < 1e-6 for k in lh)
        assert abs(rh.extra["global_mean"] - rd.extra["global_mean"]) < 1e-9


def test_prepare_columns_global_mean_is_the_finite_mean_of_the_criterion_dtype_column():
    """A column with NaN and a column without give the means the host fit takes."""
    a = np.array([1.0, np.nan, 3.0], dtype=np.float32)
    b = np.array([1.0, 2.0, 3.5], dtype=np.float32)
    _, gm = prepare_columns([a, b])
    assert gm[0] == pytest.approx(2.0) and gm[1] == pytest.approx(float(b.mean()))
