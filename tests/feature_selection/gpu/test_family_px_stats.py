"""The family gate's per-column level statistics come from one kernel (a warp per column by default, the thread-per-column kernel kept): the ``xlogx`` sum of the level counts and the occupied-level count of every column.

They replace a gather, two sums, a comparison, a join and a cast per column group; the sum is the same set of table values (added in another order) and the counts are equal.
"""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _family_maxt_gate_device as D


@pytest.mark.parametrize("route", ["warp", "elementwise"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("k,cap", [(1, 2), (37, 10), (500, 64), (9, 100)])
def test_the_kernel_equals_the_gather_and_sums(k, cap, dtype, route):
    """Random level counts with empty levels: the sums equal ``table[px].sum(axis=1)`` to rounding of the order and the occupied counts are equal."""
    rng = np.random.default_rng(k + cap)
    n = 5000
    table = cp.asarray((np.arange(n + 1) * np.log(np.maximum(np.arange(n + 1), 1))).astype(dtype))
    px = cp.asarray(rng.integers(0, 300, (k, cap)) * (rng.random((k, cap)) < 0.7))
    ca = cp.empty(k, dtype=table.dtype)
    occ = cp.empty(k, dtype=cp.int16)
    if route == "warp":
        D.px_stats(cp, px, table, ca, occ)
    else:
        D._px_stats_kernel(cp)(px, table, np.int32(cap), ca, occ)
    want = table[px].sum(axis=1)
    rtol = 1e-6 if dtype == np.float32 else 1e-13
    assert np.allclose(cp.asnumpy(ca), cp.asnumpy(want), rtol=rtol, atol=0)
    assert cp.array_equal(occ.astype(cp.int64), (px > 0).sum(axis=1))


def test_the_gate_reads_the_stats_in_one_launch(monkeypatch):
    """The gate's construction calls ``px_stats`` once per column group and keeps the occupied counts it wrote."""
    calls = []
    real = D.px_stats
    monkeypatch.setattr(D, "px_stats", lambda *a: (calls.append(a[1].shape), real(*a))[1])
    rng = np.random.default_rng(3)
    codes = rng.integers(0, 6, (400, 5)).astype(np.int8)
    codes[:, 4] = 0
    y = rng.integers(0, 3, 400)
    gate = D._FamilyOnDevice(cp, [cp.asarray(codes)], y, 3)
    assert calls and sum(s[0] for s in calls) == codes.shape[1]
    want = np.array([len(np.unique(codes[:, j])) for j in range(codes.shape[1])])
    assert np.array_equal(gate.nx_occ, want)


@pytest.mark.parametrize("warp", ["1", "0"])
def test_both_kernels_serve_the_gate(warp, monkeypatch):
    """The gate's occupied counts are the distinct levels of each column on the warp kernel (default) and on the kept thread-per-row kernel (``MLFRAME_PX_STATS_WARP=0``)."""
    monkeypatch.setenv("MLFRAME_PX_STATS_WARP", warp)
    rng = np.random.default_rng(13)
    codes = rng.integers(0, 7, (600, 9)).astype(np.int8)
    codes[:, 2] = 3
    gate = D._FamilyOnDevice(cp, [cp.asarray(codes)], rng.integers(0, 2, 600), 2)
    assert np.array_equal(gate.nx_occ, [len(np.unique(codes[:, j])) for j in range(9)])
