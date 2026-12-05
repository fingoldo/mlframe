"""The fused pre-transform kernel of the conditional routing makes the host's pre-transformed columns, drops the constant ones, and the routing cells built on it are the host's."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _orthogonal_routing_device as D
from mlframe.feature_selection.filters import _orthogonal_routing_fe as R
from mlframe.feature_selection.filters._orth_pretransform_twin_gpu import PRETRANSFORM_CODE, orth_pretransform_dev
from tests._cuda_require import require_cuda_device


def _frame(n: int = 5003) -> pd.DataFrame:
    """Columns with a heavy tail, a sign change, exact zeros, a non-finite value and a constant."""
    rng = np.random.default_rng(4)
    a = rng.standard_normal(n).astype(np.float32)
    b = np.exp(rng.standard_normal(n)).astype(np.float32)
    c = a.copy()
    c[::7] = 0.0
    d = rng.random(n).astype(np.float32)
    d[3] = np.nan
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "k": np.full(n, 3.0, dtype=np.float32)})


def test_kernel_matches_host_pre_transforms():
    """Every variant of every column equals ``apply_pre_transform`` to float32 rounding, for a size that is not a multiple of the tile."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    x = _frame()[["a", "b", "c"]].to_numpy().T.copy()
    names = list(PRETRANSFORM_CODE)
    ia = np.repeat(np.arange(3, dtype=np.int32), len(names))
    code = np.tile(np.array([PRETRANSFORM_CODE[v] for v in names], dtype=np.int32), 3)
    sd = np.repeat(x.astype(np.float64).std(axis=1), len(names)).astype(np.float32)
    out = cp.asnumpy(orth_pretransform_dev(cp.asarray(x), ia, code, sd, "float"))
    assert out.shape == (x.shape[1], 3 * len(names))
    for k in range(out.shape[1]):
        want = R.apply_pre_transform(x[ia[k]], names[k % len(names)])
        np.testing.assert_allclose(out[:, k], want, rtol=2e-5, atol=2e-5)


def test_block_drops_constant_variants_in_host_order():
    """The constant column gives only variants the host also drops: its ``raw`` and ``tanh`` outputs are constant, the entries keep the host order."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    X = _frame()
    cols = list(X.columns)
    got = D._pretransform_block_on_device(cp, X, cols, R.PRE_TRANSFORM_NAMES, np.float32)
    assert got is not None, "the fused pre-transform path was not taken"
    block, entries = got
    host = D._host_pretransform_entries(X, cols, R.PRE_TRANSFORM_NAMES, np.float32)
    assert [(c, p) for c, p, _ in entries] == [(c, p) for c, p, _ in host]
    assert block.shape == (len(X), len(host))
    for j in (0, len(host) // 2, len(host) - 1):
        np.testing.assert_allclose(cp.asnumpy(block[:, j]), host[j][2], rtol=2e-5, atol=2e-5)


def test_unknown_variant_declines():
    """A pre-transform outside the kernel makes the helper decline, so the host builds the columns."""
    cp = pytest.importorskip("cupy")
    require_cuda_device()
    assert D._pretransform_block_on_device(cp, _frame(300), ["a"], ("raw", "no_such_variant"), np.float32) is None
