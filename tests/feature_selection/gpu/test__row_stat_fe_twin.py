"""Device standardised block matches the host ``_standardised_block``, with non-finite cells set to 0 and the block transposed to ``(p, n)``."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._row_stat_fe import _standardised_block
from mlframe.feature_selection.filters._row_stat_fe_twin_gpu import standardised_block_gpu


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


@pytest.mark.parametrize("seed,n,p", [(0, 4000, 6), (1, 1000, 1)])
def test_standardised_block_device_matches_host(seed, n, p):
    """``standardised_block_gpu`` matches the host ``_standardised_block`` within 1e-5 on a block with NaN and inf cells, returning a ``(p, n)`` array."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, p)) * 10.0 + 3.0
    A[::17, 0] = np.nan
    A[::23, -1] = np.inf
    mu = np.nanmean(np.where(np.isfinite(A), A, np.nan), axis=0)
    sd = np.nanstd(np.where(np.isfinite(A), A, np.nan), axis=0) + 1e-3
    host = _standardised_block(A, mu, sd)
    dev = standardised_block_gpu(A, mu, sd)
    assert dev is not None
    assert dev.shape == (p, n)
    max_err = float(np.max(np.abs(host - dev)))
    assert max_err < 1e-5, f"max abs error {max_err}"
