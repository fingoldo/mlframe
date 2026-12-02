"""The relevance filter of the grouped aggregates scores its columns in one batched workload with the values of the per-column calls."""

import importlib.util

import numpy as np
import pytest

from mlframe.feature_selection.filters import _grouped_agg_fe as G
from mlframe.feature_selection.filters._mi_greedy_cmi_fe import _cmi_from_binned, _cmi_gpu_enabled, quantile_bin_columns


@pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="the device CMI needs cupy")
def test_batched_marginal_mi_equals_the_per_column_values(monkeypatch):
    """Thirty binned columns against a binary target: equal to ``_cmi_from_binned(column, y, None)`` to rounding."""
    monkeypatch.setenv("MLFRAME_FE_GPU_STRICT", "1")
    monkeypatch.setenv("MLFRAME_CMI_GPU", "1")
    n = 12000
    if not _cmi_gpu_enabled(n=n, p=30, min_p=2):
        pytest.skip("the device CMI is not available on this host")
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 30))
    y = (X[:, 0] + 0.5 * X[:, 3] + rng.normal(size=n) > 0).astype(int)
    binned = list(quantile_bin_columns(X, 10))
    y_bin = G._dense_target_codes(y)
    cols = [f"c{i}" for i in range(30)]
    got = G._marginal_mis_batched(cols, binned, y_bin)
    assert got is not None and set(got) == set(cols)
    assert cols and binned
    for c, xb in zip(cols, binned):
        assert got[c] == pytest.approx(float(_cmi_from_binned(xb, y_bin, None)), abs=1e-9)


def test_a_single_column_is_left_to_the_per_column_call():
    """One column is not batched."""
    assert G._marginal_mis_batched(["a"], [np.zeros(10, dtype=np.int64)], np.zeros(10, dtype=np.int64)) is None
