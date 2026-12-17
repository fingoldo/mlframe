"""The per-column statistics of every non-polynomial basis come from one elementwise launch and equal the cupy chain they replace, cells and host params alike."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

pytestmark = pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")


@pytest.mark.parametrize("real", [np.float32, np.float64])
@pytest.mark.parametrize("basis", ["fourier", "pade", "rbf", "sigmoid"])
def test_fused_statistics_equal_the_chain(monkeypatch, basis, real):
    """Cells and params are bit-equal between the fused statistics and the reference chain, with constant, tiny-range and wide columns, and the kernel ran."""
    import cupy as cp

    from mlframe.feature_selection.filters.hermite_fe import _nonpoly_cells_gpu as g

    rng = np.random.default_rng(7)
    n = 3000
    host = rng.standard_normal((n, 12)) * rng.uniform(0.1, 50.0, 12) + rng.uniform(-100.0, 100.0, 12)
    host[:, 2] = 4.5  # constant: the degenerate branch
    host[:, 5] = 1e7 + rng.random(n) * 1e-4  # a range below the relative tolerance
    host[:, 8] = rng.integers(0, 3, n) * 1e-13  # magnitude below 1: the rbf floor and the sigmoid iqr floor
    M = cp.asarray(host.astype(real))
    calls = []
    real_kernel = g._column_stats_kernel

    def spy(cp_mod):
        """Count the fetches of the statistics kernel."""
        calls.append(1)
        return real_kernel(cp_mod)

    monkeypatch.setattr(g, "_column_stats_kernel", spy)
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_FUSED", "0")
    want = g.nonpoly_block_gpu(cp, M, basis, [1, 2, 3], with_params=True)
    assert not calls
    monkeypatch.setenv("MLFRAME_NONPOLY_PARAMS_FUSED", "1")
    got = g.nonpoly_block_gpu(cp, M, basis, [1, 2, 3], with_params=True)
    assert calls, "the fused statistics kernel did not run"
    assert got[1] == want[1]
    np.testing.assert_array_equal(cp.asnumpy(got[0]), cp.asnumpy(want[0]))
    assert len(got[2]) == len(want[2])
    for p_got, p_want in zip(got[2], want[2]):
        assert p_got.keys() == p_want.keys()
        for k in p_got:
            np.testing.assert_array_equal(np.asarray(p_got[k]), np.asarray(p_want[k]), err_msg=k)
