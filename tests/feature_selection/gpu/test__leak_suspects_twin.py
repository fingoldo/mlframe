"""Device leak score equals the host `leak_score` for a binary and a continuous target, for two seeds."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")

from mlframe.feature_selection.filters._leak_suspects import leak_score
from mlframe.feature_selection.filters._leak_suspects_twin_gpu import leak_score_dev


@pytest.mark.parametrize("seed", [0, 1])
def test_leak_score_device_matches_host(seed):
    """``leak_score_dev`` equals the host ``leak_score`` within 1e-9 for a binary, a continuous and a multi-class target."""
    _needs_gpu()
    rng = np.random.default_rng(seed)
    n = 4000
    yb = rng.integers(0, 2, n)
    col_b = yb + rng.standard_normal(n)
    yc = rng.standard_normal(n)
    col_c = yc + 0.5 * rng.standard_normal(n)
    yc_multi = rng.integers(0, 20, n).astype(np.float64)
    col_m = yc_multi + rng.standard_normal(n)
    errs = []
    for col, y in ((col_b, yb), (col_c, yc), (col_m, yc_multi)):
        host = leak_score(col, y)
        dev = leak_score_dev(col, y)
        assert dev is not None
        errs.append(abs(host - dev))
    max_err = max(errs)
    print(f"seed {seed} max abs error {max_err}")
    assert max_err < 1e-9
