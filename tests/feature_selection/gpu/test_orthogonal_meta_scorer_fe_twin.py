"""Device Pearson columns and dcor proxy match the host ``_pearson_columns`` and ``_dcor_proxy_columns`` for two seeds; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._orthogonal_meta_scorer_fe import _dcor_proxy_columns, _pearson_columns
from mlframe.feature_selection.filters._orthogonal_meta_scorer_fe_twin_gpu import dcor_proxy_columns_dev, pearson_columns_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, m=1500, k=6):
    """Columns with linear, monotone and symmetric (quadratic) dependence on the target, and noise."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(m, k))
    y = A[:, 0] + 0.5 * A[:, 1] ** 2 + 0.1 * rng.normal(size=m)
    A[:, 2] = np.exp(A[:, 2])
    return A, y


@pytest.mark.parametrize("seed", [0, 1])
def test_pearson_columns_device_matches_host(seed):
    """Device Pearson column correlations match the host ``_pearson_columns`` to within 1e-10."""
    _needs_gpu()
    A, y = _data(seed)
    host = _pearson_columns(A, y)
    dev = pearson_columns_dev(A, y)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} pearson max abs error {max_err}")
    assert max_err < 1e-10


@pytest.mark.parametrize("seed", [0, 1])
def test_dcor_proxy_columns_device_matches_host(seed):
    """Device dcor proxy columns match the host ``_dcor_proxy_columns`` in shape and to within 1e-9."""
    _needs_gpu()
    A, y = _data(seed)
    host = _dcor_proxy_columns(A, y)
    dev = dcor_proxy_columns_dev(A, y)
    assert dev is not None
    assert host.shape == dev.shape
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} dcor proxy max abs error {max_err}")
    assert max_err < 1e-9
