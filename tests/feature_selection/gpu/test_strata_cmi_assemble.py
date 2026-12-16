"""The strata null takes its shared ``(x, z)`` term from the first shuffled row and assembles the CMI of every shuffle in one block kernel.

A shuffle inside the strata keeps the ``(x, z)`` joint, so the byte row the shuffle already wrote replaces the cast of ``x_sorted`` and an all-zero ``y``; ``strata_cmi_assemble`` sums the
``(x, z)`` block partials itself, so the reduction of that term, the two copies of its broadcast and the generic assembly launch are gone. Values agree with the dense route to rounding.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _cmi_null_strata_gpu as G
from mlframe.feature_selection.filters import _fe_batched_mi_cmi as A
from mlframe.feature_selection.filters import _fe_batched_mi as B  # imported before any patch: it binds ``_cmi_assemble`` by a from-import
from mlframe.feature_selection.filters import _fe_cmi_perm_null_gpu as m


def _shuffles(n=6000, kz=700, kx=8, ky=3, nperm=9, seed=0):
    """Device support, target, z-sorted layout, candidate in that order and ``nperm`` within-stratum shuffles of it."""
    rng = np.random.default_rng(seed)
    z, x, y = rng.integers(0, kz, n), rng.integers(0, kx, n), rng.integers(0, ky, n)
    z_d, x_d, y_d = cp.asarray(z), cp.asarray(x), cp.asarray(y)
    z_for_cmi, order_d, z_rank_d = m._stratum_layout(cp, z_d, None, None, n)
    xs = x_d[order_d]
    flat = m._flat_within_stratum_shuffle(cp, cp.random.RandomState(seed + 1), xs, z_rank_d, nperm, kx, int(z_rank_d[-1, 0]) + 1)
    return y_d, y, z_for_cmi, order_d, z_rank_d, xs, flat


@pytest.mark.parametrize("srank", [False, True])
@pytest.mark.parametrize("kz,kx", [(300, 5), (5000, 12)])
def test_the_joint_without_y_equals_the_joint_with_a_zero_y(kz, kx, srank):
    """``ys=None`` (a zero ``y`` stride, the row read as its own cell) gives the partials an all-zero ``y`` with one ``y`` level gives, for both kernels and one or many blocks."""
    _y_d, _y, _zc, _order, z_rank_d, xs, _flat = _shuffles(n=20000, kz=kz, kx=kx)
    row = xs.astype(cp.uint8)[None, :]
    S = int(z_rank_d[-1, 0]) + 1
    srank_d, starts = G._strata_runs(cp, z_rank_d[:, 0], S)
    rk = srank_d if srank else None
    h0, k0 = G.strata_joint_partials(cp, row, cp.zeros(row.shape[1], dtype=cp.uint8), starts, kx, 1, rk)
    h1, k1 = G.strata_joint_partials(cp, row, None, starts, kx, 1, rk)
    assert h1.shape == h0.shape and int(h1.shape[1]) == (S + 127) // 128
    assert cp.array_equal(h1, h0) and cp.array_equal(k1, k0)


def test_the_joint_without_y_reads_one_row_only():
    """Several rows with ``ys=None`` would read every row's cell from the first one; the call refuses them."""
    _y_d, _y, _zc, _order, z_rank_d, _xs, flat = _shuffles()
    S = int(z_rank_d[-1, 0]) + 1
    _srank, starts = G._strata_runs(cp, z_rank_d[:, 0], S)
    with pytest.raises(ValueError):
        G.strata_joint_partials(cp, flat.astype(cp.uint8), None, starts, 8, 1)


@pytest.mark.parametrize("nb,P", [(1, 25), (37, 9), (300, 257)])
def test_the_assembly_equals_the_reduced_generic_formula(nb, P):
    """Random partials (one block, several, more shuffles than threads): the kernel equals the sum of the partials put through the generic assembly, to rounding of the sum order."""
    rng = np.random.default_rng(nb + P)
    hxz = cp.asarray(rng.uniform(0.0, 0.01, (1, nb)))
    kxz = cp.asarray(rng.integers(0, 50, (1, nb)).astype(np.int32))
    h_xyz = cp.asarray(rng.uniform(0.0, 3.0, P))
    k_xyz = cp.asarray(rng.integers(0, 9000, P).astype(np.int64))
    hc, kc, inv2n = 0.37, -41.0, 1.0 / 12000.0
    got = G.strata_cmi_from_partials(cp, hxz, kxz, h_xyz, k_xyz, hc, kc, inv2n)
    h_xz = cp.full(P, float(hxz.sum()))
    k_xz = cp.full(P, int(kxz.sum()), dtype=cp.int64)
    want = A._cmi_assemble(h_xz, h_xyz, hc, k_xyz, k_xz, kc, inv2n)
    assert got.dtype == cp.float64 and got.shape == (P,)
    assert np.allclose(cp.asnumpy(got), cp.asnumpy(want), rtol=0, atol=1e-13)
    assert (cp.asnumpy(got) >= 0).all()


@pytest.mark.parametrize("kz,kx,ky", [(700, 8, 3), (3000, 10, 2)])
def test_the_null_ignores_x_sorted_and_runs_the_strata_assembly(kz, kx, ky, monkeypatch):
    """Without ``order_d`` and ``x_sorted`` the null is the same vector (the ``(x, z)`` term comes from a shuffled row), the one-block assembly runs and the generic one does not."""
    y_d, y_host, z_for_cmi, order_d, z_rank_d, xs, flat = _shuffles(kz=kz, kx=kx, ky=ky)
    calls = {"strata": 0}
    real = G.strata_cmi_from_partials

    def _spy(*args, **kwargs):
        """Count the strata assembly."""
        calls["strata"] += 1
        return real(*args, **kwargs)

    def _no_generic(*args, **kwargs):
        """The generic assembly must not run on this route."""
        raise AssertionError("the generic CMI assembly ran on the strata route")

    monkeypatch.setattr(G, "strata_cmi_from_partials", _spy)
    monkeypatch.setattr(A, "_cmi_assemble", _no_generic)
    monkeypatch.setattr(B, "_cmi_assemble", _no_generic)
    got = G.strata_null_cmi(cp, flat, y_d[order_d], z_rank_d[:, 0], z_for_cmi, y_d, kx, None, None)
    assert got is not None and calls["strata"] == 1
    n, nperm = int(xs.shape[0]), int(flat.shape[0])
    xp = cp.empty((n, nperm), dtype=cp.int64)
    xp[order_d, :] = flat.T
    monkeypatch.undo()
    want = m._batched_cmi_resident_chunked(xp, y_host, z_for_cmi, shared_xz=True)
    assert np.allclose(cp.asnumpy(got), cp.asnumpy(want), rtol=0, atol=1e-12)


@pytest.mark.parametrize("kz,kx,ky", [(700, 120, 20), (3000, 200, 6), (260, 94, 30)])
def test_a_candidate_too_wide_for_private_histograms_stays_on_the_strata_route(kz, kx, ky):
    """An ``x`` above 93 levels: 128 private ``x`` histograms exceed a block's 48 KiB, so the ``(x, z)`` term is counted by the wide kernels; the route answers (no decline to the dense
    route through a failed launch) and equals the dense route."""
    y_d, y_host, z_for_cmi, order_d, z_rank_d, xs, flat = _shuffles(n=20000, kz=kz, kx=kx, ky=ky, nperm=7)
    got = G.strata_null_cmi(cp, flat, y_d[order_d], z_rank_d[:, 0], z_for_cmi, y_d, kx, order_d, xs)
    assert got is not None
    n, nperm = int(xs.shape[0]), int(flat.shape[0])
    xp = cp.empty((n, nperm), dtype=cp.int64)
    xp[order_d, :] = flat.T
    want = m._batched_cmi_resident_chunked(xp, y_host, z_for_cmi, shared_xz=True)
    assert np.allclose(cp.asnumpy(got), cp.asnumpy(want), rtol=0, atol=1e-12)
