"""The KSG block preparation in one launch equals the cupy chain up to the order of its sums (far below the 1e-10 noise), kept rows, constant columns and both input types included."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _ksg_cd_gpu as K
from mlframe.feature_selection.filters import _ksg_prepare_gpu as P


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("width, rows", [(5, 3001), (1, 70), (17, 20000)])
def test_one_launch_equals_the_cupy_chain(dtype, keep, width, rows):
    """Same values to a few ulps of the scaled column; a constant column is scaled by 1 and gets the noise of mean |x| = its absolute value."""
    rng = np.random.default_rng(width + rows)
    x = (rng.standard_normal((width, rows)) * rng.uniform(0.1, 50.0, (width, 1)) + rng.uniform(-5, 5, (width, 1))).astype(dtype)
    x[0] = dtype(3.5)  # a constant column
    draw = cp.asarray(rng.random(rows))
    keep_idx = cp.asarray(np.flatnonzero(rng.random(rows) < 0.8)) if keep else None
    want = K._prepare_block_device(cp, cp.asarray(x), draw, keep_idx)
    got = P.prepare_block(cp, cp.asarray(x), draw, keep_idx)
    assert got is not None and got.shape == want.shape and got.dtype == cp.float64
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(want), rtol=1e-13, atol=1e-15)
    noise = cp.asnumpy(got[0]) - 3.5
    expected = 1e-10 * 3.5 * cp.asnumpy(draw if keep_idx is None else draw[keep_idx])
    np.testing.assert_allclose(noise, expected, rtol=0, atol=5e-16)  # 3.5 + noise is a double near 3.5: its rounding is half an ulp of 3.5


def test_the_route_takes_the_one_launch_form(monkeypatch):
    """``_prepare_block_fused`` answers from the kernel (the chain is not run) and declines to the chain for a block the kernel does not take."""
    chain = []
    real = K._prepare_block_device
    monkeypatch.setattr(K, "_prepare_block_device", lambda *a: (chain.append(1), real(*a))[1])
    x = cp.asarray(np.random.default_rng(1).standard_normal((3, 500)))
    draw = cp.asarray(np.random.default_rng(2).random(500))
    K._prepare_block_fused(cp, x, draw, None)
    assert chain == []
    K._prepare_block_fused(cp, x[:, ::2], draw[::2], None)  # not contiguous
    assert chain == [1]
