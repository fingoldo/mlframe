"""Device floored tail dependence matches the host ``_tail_dep_columns_njit`` for two seeds and both tails; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._orthogonal_copula_mi_fe import _rank_to_uniform
from mlframe.feature_selection.filters._orthogonal_tail_dependence_fe import _tail_dep_columns_njit
from mlframe.feature_selection.filters._orthogonal_tail_dependence_fe_twin_gpu import tail_dep_columns_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=3000, k=5):
    """Columns with an upper-tail co-exceedance with the target, and independent columns."""
    rng = np.random.default_rng(seed)
    y = rng.normal(size=n)
    cols = rng.normal(size=(k, n))
    cols[0] = np.where(y > np.quantile(y, 0.9), y + 0.1 * rng.normal(size=n), rng.normal(size=n))
    cols[1] = -y + rng.normal(size=n)
    return cols.astype(np.float64), y  # Intentional float64: host reference values


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("q", [0.9, 0.95])
@pytest.mark.parametrize("real", ["double", "float"])
def test_tail_dependence_device_matches_host(seed, q, real):
    """Device floored tail dependence matches the host _tail_dep_columns_njit to 1e-12 (double) or 1e-6 (float)."""
    _needs_gpu()
    cols, y = _data(seed)
    v = _rank_to_uniform(y)
    host = np.zeros(cols.shape[0], dtype=np.float64)  # Intentional float64: host reference output
    _tail_dep_columns_njit(np.ascontiguousarray(cols), np.ascontiguousarray(v, dtype=np.float64), float(q), host, False)
    dev = tail_dep_columns_dev(cols, y, q, real=real)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} q {q} real {real} max abs error {max_err}")
    assert max_err < (1e-12 if real == "double" else 1e-6)
