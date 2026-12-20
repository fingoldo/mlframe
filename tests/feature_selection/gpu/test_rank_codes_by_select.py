"""The rank codes from radix-selected cuts equal the sort-based codes, the float32 rank binner takes that path, and the gate grid's row-major blocks keep the criterion type."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_rank_codes_select as sel
from mlframe.feature_selection.filters import _gpu_resident_rank_bin as rb


def _awkward_columns(n: int, k: int, seed: int) -> np.ndarray:
    """A float32 ``(n, k)`` matrix whose columns hold every tie shape the rank rule must place: zeros, half zeros, integers, rounded values, a run across a bin edge, signed zeros, infinities."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, max(k, 7))).astype(np.float32)
    X[:, 0] = 0.0
    X[: n // 2, 1] = 0.0
    X[:, 2] = rng.integers(0, 5, n)
    X[:, 3] = np.round(X[:, 3] * 2) / 2
    X[n // 3 : n // 3 + max(3, n // 20), 4] = 0.25
    X[::2, 5] = -0.0
    X[1::2, 5] = 0.0
    X[: n // 10, 6] = np.inf
    X[n // 10 : n // 5, 6] = -np.inf
    return np.ascontiguousarray(X[:, :k])


@pytest.mark.parametrize("n,k,nb", [(997, 37, 12), (10007, 50, 10), (5003, 9, 255), (40, 8, 20), (12, 8, 20)])
@pytest.mark.parametrize("out_dtype", [np.int32, np.uint8])
def test_select_codes_equal_the_sort_codes(n, k, nb, out_dtype):
    """Every column shape and size (below, at and far above the bin count) gives the sort path's codes bit for bit, in either output type."""
    Xd = cp.asarray(_awkward_columns(n, k, 7))
    got = sel.rank_codes_by_select(cp, Xd, nb, out_dtype)
    assert got is not None and got.dtype == np.dtype(out_dtype)
    ref = rb.rank_bin_codes_batch_gpu_resident_reference(Xd, nb)
    assert bool(cp.array_equal(got.astype(cp.int32), ref.astype(cp.int32)))


def test_select_codes_in_column_blocks_equal_one_block(monkeypatch):
    """The codes computed one or three columns at a time are those of one launch over the whole matrix."""
    from mlframe.feature_selection.filters import _device_blocks as blocks

    Xd = cp.asarray(_awkward_columns(3001, 10, 3))
    whole = sel.rank_codes_by_select(cp, Xd, 16)
    for width in (1, 3):
        monkeypatch.setattr(blocks, "first_block", lambda cp_, n, k, itemsize, multiple, w=width: w)
        assert bool(cp.array_equal(sel.rank_codes_by_select(cp, Xd, 16), whole))


@pytest.mark.parametrize("case", ["float64", "nan", "one_bin", "too_many_byte_bins", "empty"])
def test_inputs_outside_the_select_path_decline(case):
    """Double input, a NaN, one bin, more than 255 bins for byte codes and an empty matrix return None (the caller sorts)."""
    X = _awkward_columns(500, 4, 1)
    nb, out_dtype = 10, np.int32
    if case == "float64":
        X = X.astype(np.float64)  # Intentional float64: the double input the select path declines
    elif case == "nan":
        X[3, 2] = np.nan
    elif case == "one_bin":
        nb = 1
    elif case == "too_many_byte_bins":
        nb, out_dtype = 300, np.uint8
    else:
        X = X[:, :0]
    assert sel.rank_codes_by_select(cp, cp.asarray(X), nb, out_dtype) is None


def test_the_float32_rank_binner_takes_the_select_path(monkeypatch):
    """A float32 matrix without NaN is binned by the select (the sort is never reached), with the reference codes."""
    Xd = cp.asarray(_awkward_columns(2003, 12, 5))
    ref = rb.rank_bin_codes_batch_gpu_resident_reference(Xd, 14)
    calls: list = []
    real = sel.rank_codes_by_select

    def spy(*a, **kw):
        """Record the select call and run it."""
        out = real(*a, **kw)
        calls.append(out is not None)
        return out

    monkeypatch.setattr(sel, "rank_codes_by_select", spy)
    monkeypatch.setattr(rb, "device_argsort", lambda *a, **kw: pytest.fail("the sort ran"))
    got = rb.rank_bin_codes_batch_gpu_resident(Xd, 14)
    assert calls == [True]
    assert bool(cp.array_equal(got, ref))


def test_byte_codes_give_the_mi_of_the_widened_sort_codes(monkeypatch):
    """The plug-in rank MI from the select's byte codes equals the MI from the sort path's int64 codes, and the byte path ran."""
    rng = np.random.default_rng(11)
    X = _awkward_columns(4001, 9, 11)
    y = rng.integers(0, 3, 4001)
    Xd, yd = cp.asarray(X), cp.asarray(y)
    dtypes: list = []
    from mlframe.feature_selection.filters import _fe_batched_mi as bm

    real_mi = bm.binned_mi_from_codes_gpu

    def spy_mi(codes, *a, **kw):
        """Record the code type the MI kernel receives."""
        dtypes.append(codes.dtype)
        return real_mi(codes, *a, **kw)

    monkeypatch.setattr(bm, "binned_mi_from_codes_gpu", spy_mi)
    by_bytes = rb.plugin_mi_classif_batch_rank_cuda_resident(Xd, yd, 12)
    monkeypatch.setattr(sel, "rank_codes_by_select", lambda *a, **kw: None)
    by_sort = rb.plugin_mi_classif_batch_rank_cuda_resident(Xd, yd, 12)
    assert dtypes == [np.dtype(np.uint8), np.dtype(np.int64)]
    np.testing.assert_array_equal(np.asarray(by_bytes), np.asarray(by_sort))


@pytest.mark.parametrize("mode", ["mask", "select"])
@pytest.mark.parametrize("out_ctype", ["float", "double"])
def test_row_major_tau_grid_block_is_the_transposed_column_major_block(mode, out_ctype):
    """The row-major block written into a column slice of the rank matrix holds the column-major kernel's elements, in the requested type."""
    from mlframe.feature_selection.filters._resident_candidate_mi import _tau_grid_block

    rng = np.random.default_rng(2)
    n = 777
    cols = tuple(rng.standard_normal(n) for _ in range(2 if mode == "mask" else 3))
    ctup = ("a", "c") if mode == "mask" else ("a", "b", "c")
    taus = cp.asarray(np.array([-0.5, 0.0, 0.3, 1.1]))
    dt = cp.float32 if out_ctype == "float" else cp.float64  # Intentional float64: the double output case
    cm_out = cp.empty((4, n), dtype=dt)
    _tau_grid_block(cp, mode, ctup, cols, taus, out_ctype, cm_out, True)
    big = cp.zeros((n, 7), dtype=dt)
    _tau_grid_block(cp, mode, ctup, cols, taus, out_ctype, big[:, 2:6], False)
    assert bool(cp.array_equal(big[:, 2:6], cm_out.T))
    assert not bool(big[:, :2].any()) and not bool(big[:, 6:].any())


@pytest.mark.parametrize("n,nb", [(3001, 10), (3001, 255), (12, 20)])
def test_the_first_codes_kernel_writes_the_tiled_kernels_codes(n, nb):
    """The kept one-thread-an-element kernel, fed the select's keys and the cut index, writes the codes of the tiled shared-cut kernel the path launches."""
    from mlframe.feature_selection.filters._gpu_resident_rank_bin import _bin_boundaries
    from mlframe.feature_selection.filters.discretization._quantile_select_gpu import order_stat_keys_device

    Xd = cp.asarray(_awkward_columns(n, 40, 9))
    starts = _bin_boundaries(n, nb)[:-1]
    ranks = np.unique(starts - 1)
    at = cp.asarray(np.searchsorted(ranks, starts - 1).astype(np.int32))
    keys = order_stat_keys_device(cp, cp.ascontiguousarray(Xd.T), ranks)
    out = cp.empty((n, 40), dtype=cp.uint8)
    sel.rank_codes_kernel(cp, np.uint8)(((n * 40 + 255) // 256,), (256,), (Xd, keys, at, np.int64(n), np.int32(40), np.int64(40), np.int64(0), np.int32(ranks.shape[0]), np.int32(starts.shape[0]), out))
    assert bool(cp.array_equal(out, sel.rank_codes_by_select(cp, Xd, nb, np.uint8)))
