"""The device held-out cubic gate agrees with the host ``_heldout_smooth_r2_fast`` column by column."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _scores(n, ties):
    """The device scores, the columns and the host scorer with its prep of smooth, oscillating, tied and noise columns."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._heldout_gate_gpu import prefetch_heldout_r2
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe import _heldout_smooth_r2_fast, _heldout_smooth_r2_prep

    rng = np.random.default_rng(3)
    u = rng.standard_normal(n).astype(np.float32)
    y = (np.sin(3 * u) + 0.3 * u + 0.1 * rng.standard_normal(n)).astype(np.float32)
    cols = {"smooth": u, "osc": (u * 0.5).astype(np.float32), "noise": rng.standard_normal(n).astype(np.float32), "lognorm": np.exp(u).astype(np.float32)}
    if ties:
        cols["tied"] = np.round(u).astype(np.float32)
        cols["const"] = np.full(n, 3.3, dtype=np.float32)
    prep = _heldout_smooth_r2_prep(y)
    got = prefetch_heldout_r2(cols, prep, _heldout_smooth_r2_fast)
    return got, cols, lambda x: _heldout_smooth_r2_fast(x, prep)


def test_heldout_gate_matches_host_without_ties():
    """Continuous columns."""
    got, cols, host = _scores(20000, False)
    assert set(got) == set(cols)
    assert bool(cols) and all(got[c] == pytest.approx(host(x), abs=2e-4) for c, x in cols.items())


def test_heldout_gate_matches_host_with_ties_and_constant():
    """Tied and constant columns (the constant one goes to the host)."""
    got, cols, host = _scores(20000, True)
    assert set(got) == set(cols)
    assert bool(cols) and all(got[c] == pytest.approx(host(x), abs=2e-4) for c, x in cols.items())


def test_kernel_moments_match_the_njit_twin():
    """The 22 moments of the fused kernel equal the njit twin's for a tied column."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe import _heldout_gate_gpu as m

    rng = np.random.default_rng(5)
    n = 5000
    x = np.round(rng.standard_normal((1, n)) * 3).astype(np.float32)
    va = np.zeros(n, dtype=bool)
    va[rng.permutation(n)[: n // 3]] = True
    yfull = rng.standard_normal(n)
    keys = m._sorted_keys(cp, cp.asarray(x))
    out = cp.zeros((1, 22), dtype=cp.float64)
    flag = cp.zeros(1, dtype=cp.int32)
    m._kernel(cp)((m._BLOCKS_PER_COLUMN, 1), (m._THREADS,), (keys, cp.asarray(va.astype(np.uint8)), cp.asarray(yfull), out, flag, np.int32(n), np.int32(10**6)))
    order = np.argsort(x[0], kind="stable")
    twin = m.heldout_moments_njit(x[0][order], order, va, yfull)
    np.testing.assert_allclose(cp.asnumpy(out)[0], twin, rtol=1e-9, atol=1e-9)
