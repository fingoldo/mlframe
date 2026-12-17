"""``seg_cmi_finish`` turns the ``(x, y, z)`` table of every column of a block into ``[cmi, k_z, k_xz, k_yz, k_xyz]`` in one launch and one read.

It replaces the three marginal sums, four entropy reductions with their counts, the assembly chain and five casts with five reads of the reference chain (kept as ``_block_cmi_chain`` for
marginals too wide for shared memory); the counts are equal and the CMI equal to rounding of the summation order, and the batched groups equal the numba twin.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _fe_batched_cmi_groups as G


def _table(b, kx, ky, kzm, fill, seed=0):
    """A random ``(b, kx, ky, kzm)`` int32 count table with about ``fill`` of its cells occupied."""
    rng = np.random.default_rng(seed)
    t = rng.integers(1, 400, (b, kx, ky, kzm)) * (rng.random((b, kx, ky, kzm)) < fill)
    return cp.asarray(t.astype(np.int32)), int(t.reshape(b, -1).sum(axis=1).max())


@pytest.mark.parametrize("b,kx,ky,kzm,fill", [(1, 2, 2, 1, 1.0), (7, 10, 3, 12, 0.4), (40, 20, 20, 8, 0.05), (3, 64, 10, 30, 0.2)])
def test_the_fused_rows_equal_the_reference_chain(b, kx, ky, kzm, fill):
    """Dense and sparse tables, one column and many, a marginal row longer than the 128 threads: counts equal, CMI equal to 1e-12."""
    t, n = _table(b, kx, ky, kzm, fill, seed=b + kx)
    got = G._block_cmi_fused(cp, t, n, b, kx, ky, kzm)
    want = G._block_cmi_chain(cp, t, n, b, kx, ky, kzm)
    assert got is not None and got.shape == (5, b)
    assert np.array_equal(got[1:], want[1:])
    assert np.allclose(got[0], want[0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("b,kx,ky,kzm,fill", [(7, 10, 3, 12, 0.4), (40, 20, 20, 8, 0.05)])
def test_the_table_kernel_equals_the_log_kernel(b, kx, ky, kzm, fill):
    """The default reads ``-p ln p`` from the entropy table of ``n`` (the same two operations per term as the kept log kernel): counts equal, CMI equal to 1e-12."""
    t, n = _table(b, kx, ky, kzm, fill, seed=3 * b)
    lut = G._block_cmi_fused(cp, t, n, b, kx, ky, kzm)
    log = G._block_cmi_fused(cp, t, n, b, kx, ky, kzm, use_log=True)
    assert np.array_equal(lut[1:], log[1:])
    assert np.allclose(lut[0], log[0], rtol=0, atol=1e-12)


def test_marginals_too_wide_for_shared_memory_decline(monkeypatch):
    """``(kx + ky + 1) * kzm`` ints past the budget: the fused form answers ``None`` and the batch runs the reference chain with the same values."""
    t, n = _table(2, 5, 4, 6, 0.5)
    monkeypatch.setattr(G, "_FIN_SMEM_BUDGET", 16)
    assert G._block_cmi_fused(cp, t, n, 2, 5, 4, 6) is None


@pytest.mark.parametrize("seed", [0, 1])
def test_the_batched_groups_run_the_fused_rows_and_equal_the_twin(seed, monkeypatch):
    """Three groups with their own conditioning codes: the fused rows run for every block and the values and cell counts equal the numba twin."""
    rng = np.random.default_rng(seed)
    n, kx, ky = 5000, 6, 3
    y = rng.integers(0, ky, n)
    groups = []
    for m, kz in [(4, 5), (2, 9), (3, 2)]:
        groups.append((cp.asarray(rng.integers(0, kx, (n, m))), cp.asarray(rng.integers(0, kz, n)), kz))
    calls = {"fused": 0}
    real = G._block_cmi_fused

    def _spy(*args, **kwargs):
        """Count the fused rows."""
        calls["fused"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(G, "_block_cmi_fused", _spy)
    got = G.batched_cmi_groups_gpu(groups, cp.asarray(y), kx, ky, return_cards=True, block_cols=4)
    want = G.batched_cmi_groups_cpu(groups, y, kx, ky, return_cards=True)
    assert calls["fused"] == 3  # nine columns in blocks of four
    assert len(got) == len(want) == 3
    for (gc, gkz, gkxz, gkyz, gkxyz), (wc, wkz, wkxz, wkyz, wkxyz) in zip(got, want):
        assert np.allclose(gc, wc, rtol=0, atol=1e-12)
        assert gkz == wkz and gkyz == wkyz
        assert np.array_equal(gkxz, wkxz) and np.array_equal(gkxyz, wkxyz)


@pytest.mark.parametrize("b,kx,ky,kzm,fill", [(1, 2, 2, 1, 1.0), (7, 10, 3, 12, 0.4), (40, 20, 20, 8, 0.05)])
def test_the_clearing_kernel_equals_the_table_kernel_and_leaves_zeros(b, kx, ky, kzm, fill):
    """``seg_cmi_finish_lut_clear`` gives the rows of ``seg_cmi_finish_lut`` bit for bit and leaves every cell of the table it read at zero."""
    t, n = _table(b, kx, ky, kzm, fill, seed=7 * b + kx)
    want = G._block_cmi_fused(cp, t.copy(), n, b, kx, ky, kzm)
    got = G._block_cmi_fused(cp, t, n, b, kx, ky, kzm, clear=True)
    assert np.array_equal(got, want)
    assert int(t.sum()) == 0


def test_batched_groups_count_into_the_workspace_with_no_memset(monkeypatch):
    """The batched groups on the default workspace make no ``cupy.zeros`` call for their joint tables, equal the memset route, and leave the workspace zero."""
    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    rng = np.random.default_rng(2)
    n = 20000
    y = rng.integers(0, 3, n)
    groups = [(cp.asarray(rng.integers(0, 6, (n, w)).astype(np.int8)), cp.asarray(rng.integers(0, kz, n).astype(np.int64)), kz) for w, kz in ((5, 4), (9, 7), (3, 2))]
    monkeypatch.setenv("MLFRAME_CMI_GROUPS_TABLE_WORKSPACE", "0")
    want = G.batched_cmi_groups_gpu(groups, y, 6, 3, return_cards=True)
    monkeypatch.setenv("MLFRAME_CMI_GROUPS_TABLE_WORKSPACE", "1")
    ran = []
    real_clear = G.kernel_finish_lut_clear
    monkeypatch.setattr(G, "kernel_finish_lut_clear", lambda cp_, real=None: (ran.append(1), real_clear(cp_))[1])
    real = cp.zeros
    shapes = []
    monkeypatch.setattr(cp, "zeros", lambda *a, **k: (shapes.append(a[0] if a else k.get("shape")), real(*a, **k))[1])
    for _ in range(2):
        got = G.batched_cmi_groups_gpu(groups, y, 6, 3, return_cards=True)
        pairs = [(a, b) for g_, w_ in zip(got, want) for a, b in zip(g_, w_)]
        assert len(got) == len(want) == 3 and len(pairs) == 3 * len(want[0])
        assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in pairs)
        assert int(zeroed_workspace(cp, "cmi_groups_joint", 1, np.int32).sum()) == 0
    assert ran and not [s for s in shapes if isinstance(s, tuple) and len(s) == 4]
