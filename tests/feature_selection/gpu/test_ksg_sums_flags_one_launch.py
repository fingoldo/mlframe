"""The KSG block sums come with their redo flags from one launch: the flagged kernel reduces its block partials in its last block and tests the ties and the finite values itself, so
no partial-sum reduction, comparison, finite test or flag arithmetic runs after it. The sums equal the original kernel's partials summed (to rounding) and the flags equal the cupy chain's."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _ksg_cd_gpu as gpu


def _inputs(n, width, n_classes, seed, ties_in=(), nan_in=()):
    """Device ``(width, n_kept)`` columns (rounded to force ties in ``ties_in``, a NaN in ``nan_in``) and the class tables of their labels."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, width))
    for c in ties_in:
        X[:, c] = np.round(X[:, c] * 2) / 2
    for c in nan_in:
        X[n // 3, c] = np.nan
    d = r.integers(0, n_classes, n).astype(np.int64)
    t = gpu._ClassTables(cp, d, n_classes, 3)
    return X[t.keep], t


def _chained(xd, t, nn):
    """The route before the flagged kernel: the original kernel's block partials summed by cupy, and the flags formed by the cupy chain on the sorted block."""
    if xd.dtype == np.float32:
        xs, ds = gpu._sorted_values_and_labels(cp, xd, t.d_dev)
    else:
        order = gpu.device_argsort(xd, axis=1)  # the same order of tied values as the route under test
        xs, ds = cp.take_along_axis(xd, order, axis=1), t.d_dev[order]
    width = xs.shape[0]
    partial = cp.empty((width, gpu._BLOCKS_PER_COLUMN), dtype=cp.float64)
    gpu.kernel(cp, xs.dtype.type, t.d_dev.dtype)((gpu._BLOCKS_PER_COLUMN, width), (gpu._THREADS,), (xs, ds, np.int64(t.n_kept), t.counts_dev, np.int32(nn), t.psi_dev, partial))
    redo = None
    if xs.dtype == np.float32:
        redo = ((xs[:, 1:] == xs[:, :-1]).sum(axis=1) > gpu._tie_pair_bound(t.n_kept)) | ~cp.isfinite(xs).all(axis=1)
    return cp.asnumpy(partial.sum(axis=1)), None if redo is None else cp.asnumpy(redo)


@pytest.mark.parametrize("skip", ["1", "0"])
@pytest.mark.parametrize("i8", ["1", "0"])
@pytest.mark.parametrize("real", [np.float32, np.float64])
@pytest.mark.parametrize("n,width", [(500, 3), (6000, 5), (40000, 2)])
def test_sums_and_flags_equal_the_chained_route(monkeypatch, skip, i8, real, n, width):
    """Identical flags for tied, non-finite and clean float32 columns, double columns, int8 and int32 labels, and sums to 1e-12 for every column the callers keep: with the tie skip a
    flagged float32 column's sum is 0 (every caller scores it again in double precision); the scratch reused for a second block gives the same and leaves its counters zero."""
    monkeypatch.setenv("MLFRAME_KSG_I8", i8)
    monkeypatch.setenv("MLFRAME_KSG_TIE_SKIP", skip)
    X, t = _inputs(n, width, 4, n + width, ties_in=(0,), nan_in=(width - 1,) if width > 2 else ())
    if real is np.float64:
        X = np.where(np.isfinite(X), X, 0.0)  # the double pass scores finite columns
    xd = cp.asarray(np.ascontiguousarray(X.T, dtype=real))
    want_sums, want_flags = _chained(xd.copy(), t, 3)
    scratch = gpu._SumsScratch(cp, width + 2)
    for _ in range(2):  # the second launch on the same buffers: the finish counters were reset by the first
        sums, flags = gpu._block_sums_device(cp, xd.copy(), t.d_dev, t.counts_dev, t.psi_dev, t.n_kept, 3, scratch)
        got = cp.asnumpy(sums)
        kept = np.isfinite(want_sums)
        if real is np.float32:
            np.testing.assert_array_equal(cp.asnumpy(flags) > 0.5, want_flags)
            assert bool(want_flags[0])  # the tied column is flagged
            if skip == "1":
                kept &= ~want_flags
                np.testing.assert_array_equal(got[want_flags], 0.0)  # its psi walks were left out
        else:
            assert flags is None
        assert kept.any()
        np.testing.assert_allclose(got[kept], want_sums[kept], rtol=1e-12)
        assert int(scratch.done.sum()) == 0 and int(scratch.col_ties.sum()) == 0


@pytest.mark.parametrize("skip", ["1", "0"])
def test_sums_and_flags_land_in_the_given_buffers(monkeypatch, skip):
    """With ``sums_out`` / ``flags_out`` the kernel writes in place (the host loop's one read-back buffer), and no cupy finite test runs after it."""
    monkeypatch.setenv("MLFRAME_KSG_TIE_SKIP", skip)
    X, t = _inputs(3000, 4, 3, 7, ties_in=(1,))
    xd = cp.asarray(np.ascontiguousarray(X.T, dtype=np.float32))
    want_sums, want_flags = _chained(xd.copy(), t, 3)
    buf = cp.full(10, -1.0)
    monkeypatch.setattr(cp, "isfinite", lambda *a, **k: pytest.fail("finite test ran"))
    sums, flags = gpu._block_sums_device(cp, xd, t.d_dev, t.counts_dev, t.psi_dev, t.n_kept, 3, gpu._SumsScratch(cp, 4), sums_out=buf[6:10], flags_out=buf[1:5])
    host = cp.asnumpy(buf)
    np.testing.assert_array_equal(host[1:5] > 0.5, want_flags)
    kept = ~want_flags if skip == "1" else np.ones(4, dtype=bool)
    np.testing.assert_allclose(host[6:10][kept], want_sums[kept], rtol=1e-12)
    assert host[0] == -1.0 and host[5] == -1.0
    assert sums.data.ptr == buf[6:].data.ptr and flags.data.ptr == buf[1:].data.ptr


@pytest.mark.parametrize("skip,want", [("1", ["kernel_column_ties", "kernel_flagged_skip"]), ("0", ["kernel_flagged"])])
def test_the_tie_skip_route_runs_by_default_on_float32_blocks(monkeypatch, skip, want):
    """A float32 block runs the tie pre-pass and the skip kernel (default), or the one flagged kernel with ``MLFRAME_KSG_TIE_SKIP=0``; a double block always the flagged kernel."""
    monkeypatch.setenv("MLFRAME_KSG_TIE_SKIP", skip)
    ran = []
    real = {name: getattr(gpu, name) for name in ("kernel_flagged", "kernel_column_ties", "kernel_flagged_skip")}

    def spy_for(name):
        """A stand-in for factory ``name`` that records the name and returns the real factory's kernel."""

        def spy(*a, **k):
            """The factory's kernel, the factory's name recorded."""
            ran.append(name)
            return real[name](*a, **k)

        return spy

    for name in real:
        monkeypatch.setattr(gpu, name, spy_for(name))
    X, t = _inputs(2000, 3, 3, 11, ties_in=(0,))
    for dtype, expected in ((np.float32, want), (np.float64, ["kernel_flagged"])):
        ran.clear()
        xd = cp.asarray(np.ascontiguousarray(X.T, dtype=dtype))
        gpu._block_sums_device(cp, xd, t.d_dev, t.counts_dev, t.psi_dev, t.n_kept, 3, gpu._SumsScratch(cp, 3))
        assert ran == expected
