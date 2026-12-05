"""Device Bandt-Pompe ids match the host `ordinal_pattern_ids` exactly, with tied and non-finite rows, for two seeds and two arities."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._ordinal_pattern_fe import ordinal_pattern_ids
from mlframe.feature_selection.filters._ordinal_pattern_fe_twin_gpu import ordinal_pattern_ids_gpu


@pytest.mark.parametrize("seed,k", [(0, 3), (1, 5)])
def test_ordinal_pattern_device_matches_host(seed, k):
    """Device Bandt-Pompe ids match the host ``ordinal_pattern_ids`` on non-NaN rows, and the NaN masks agree, for two arities."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((5000, k))
    X[::53, 0] = np.nan
    X[::61] = np.round(X[::61], 0)
    host = ordinal_pattern_ids(X, tie_policy="nan")
    dev = ordinal_pattern_ids_gpu(X, tie_policy="nan")
    assert dev is not None
    assert np.array_equal(np.isnan(host), np.isnan(dev))
    ok = ~np.isnan(host)
    assert np.array_equal(host[ok], dev[ok]), "ids differ"
