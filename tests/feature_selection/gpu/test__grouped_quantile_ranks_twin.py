"""Device CDF positions equal the host `_pct_rank_in_sorted`, including NaN and ties, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._grouped_quantile_ranks import _pct_rank_in_sorted
from mlframe.feature_selection.filters._grouped_quantile_ranks_twin_gpu import pct_rank_in_sorted_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_pct_rank_device_matches_host(seed):
    """Device percentile ranks equal the host _pct_rank_in_sorted to 1e-6 on a reference with ties and non-finite queries."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    ref = np.sort(np.round(rng.standard_normal(3000), 1))
    q = np.concatenate([rng.standard_normal(2000), [np.nan, np.inf, -np.inf]])
    host = _pct_rank_in_sorted(ref, q)
    dev = pct_rank_in_sorted_dev(ref, q)
    assert dev is not None
    max_err = float(np.max(np.abs(host.astype(np.float64) - dev.astype(np.float64))))
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-6
