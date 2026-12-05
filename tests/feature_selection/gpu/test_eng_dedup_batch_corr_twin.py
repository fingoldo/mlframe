"""Device average ranks and masked absolute Spearman match the host ``average_ranks_many`` and ``masked_abs_spearman_many`` for two seeds; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._eng_dedup_batch_corr_twin_gpu import average_ranks_many_dev, masked_abs_spearman_many_dev
from mlframe.feature_selection.filters._mrmr_fit_impl._eng_dedup_batch_corr import average_ranks_many, masked_abs_spearman_many


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _cols(seed, n=600, K=7):
    """Tie-heavy and continuous columns, all finite, and a mask with missing rows for the pair test."""
    rng = np.random.default_rng(seed)
    cols = np.empty((K, n), dtype=np.float64)  # Intentional float64: host reference values
    for k in range(K):
        cols[k] = np.round(rng.normal(size=n), 1) if k % 2 else rng.normal(size=n)
    fin = rng.random(n) > 0.15
    a = rng.normal(size=n)
    a[~fin] = np.nan
    others = cols.copy()
    others[2, rng.random(n) < 0.1] = np.nan
    return cols, a, fin, others


@pytest.mark.parametrize("seed", [0, 1])
def test_average_ranks_device_matches_host(seed):
    """The device average ranks per column match the host ``average_ranks_many`` to within 1e-12."""
    _needs_gpu()
    cols, _, _, _ = _cols(seed)
    host = np.empty_like(cols)
    average_ranks_many(cols, host)
    dev = average_ranks_many_dev(cols)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} average ranks max abs error {max_err}")
    assert max_err < 1e-12


@pytest.mark.parametrize("seed", [0, 1])
def test_masked_abs_spearman_device_matches_host(seed):
    """The device masked absolute Spearman correlations match the host ``masked_abs_spearman_many`` to within 1e-9."""
    _needs_gpu()
    _, a, fin, others = _cols(seed)
    host = np.empty(others.shape[0], dtype=np.float64)  # Intentional float64: host reference values
    masked_abs_spearman_many(np.where(fin, a, 0.0), fin, others, 1e-12, host)
    dev = masked_abs_spearman_many_dev(np.where(fin, a, 0.0), fin, others, 1e-12)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} masked abs spearman max abs error {max_err}")
    assert max_err < 1e-9
