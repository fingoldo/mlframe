"""The radix order statistics of ``_quantile_codes_gpu`` join their three digits into the float in one kernel: same bits as the reference chain and as numpy's sorted values."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _quantile_codes_gpu as qc


def _values(seed=0, cols=5, n=6000):
    """Rows of mixed sign and scale, a constant row, zeros of both signs, and ties."""
    r = np.random.default_rng(seed)
    v = (r.standard_normal((cols, n)) * r.uniform(1e-3, 1e4, (cols, 1))).astype(np.float32)
    v[1] = 2.5
    v[2, :100] = -0.0
    v[2, 100:200] = 0.0
    v[3] = np.round(v[3])
    return v


@pytest.mark.parametrize("seed", [0, 1])
def test_fused_join_equals_the_reference_chain_and_numpy(monkeypatch, seed):
    """Every rank of every row: the fused join's bits equal the reference chain's, and the values equal numpy's sorted row (0.0 and -0.0 compare equal)."""
    v = _values(seed)
    ranks = np.array([0, 1, 17, 2999, 3000, 5998, 5999], dtype=np.int64)
    monkeypatch.setenv("MLFRAME_RADIX_JOIN_FUSED", "0")
    ref = cp.asnumpy(qc._order_statistics_f32(cp, cp.asarray(v), ranks))
    monkeypatch.setenv("MLFRAME_RADIX_JOIN_FUSED", "1")
    got = cp.asnumpy(qc._order_statistics_f32(cp, cp.asarray(v), ranks))
    np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
    np.testing.assert_array_equal(got, np.sort(v, axis=1)[:, ranks])


def test_fused_join_is_the_default(monkeypatch):
    """With no switch the join kernel is built and used."""
    monkeypatch.delenv("MLFRAME_RADIX_JOIN_FUSED", raising=False)
    used = []
    real = qc._join_kernel

    def _spy(cp_mod):
        """Record that the fused join was asked for."""
        used.append(True)
        return real(cp_mod)

    monkeypatch.setattr(qc, "_join_kernel", _spy)
    qc._order_statistics_f32(cp, cp.asarray(_values()), np.array([0, 10], dtype=np.int64))
    assert used == [True]
