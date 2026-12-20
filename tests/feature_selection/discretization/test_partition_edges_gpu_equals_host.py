"""The device partition edges (one radix sort per column block) equal ``per_feature_edges``'s for every column: continuous, low-cardinality, constant, heavy-tie and sparse columns."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._adaptive_nbins import per_feature_edges
from mlframe.feature_selection.filters.discretization import _partition_edges_gpu as M

pytestmark = pytest.mark.skipif(not M.quantile_order_stats_device(np.zeros((4, 1), dtype=np.float32), 2), reason="no usable CUDA device")


def _frame(n=20000, seed=5):
    """Continuous, skewed, integer-valued, binary, constant, 95-percent-zero and heavy-tie float32 columns."""
    rng = np.random.default_rng(seed)
    cols = [rng.standard_normal(n), rng.lognormal(size=n), rng.integers(0, 6, n).astype(float), rng.integers(0, 2, n).astype(float), np.full(n, 3.0)]
    sparse = np.where(rng.random(n) < 0.95, 0.0, rng.standard_normal(n))
    ties = np.round(rng.standard_normal(n) * 40.0) / 40.0
    cols += [sparse, ties, -rng.exponential(size=n), np.where(rng.random(n) < 0.5, -0.0, 0.0) + rng.integers(0, 2000, n)]
    return np.ascontiguousarray(np.stack(cols, axis=1).astype(np.float32))


@pytest.mark.parametrize("rule", ["rice_capped", "sturges"])
def test_edges_equal_host_per_column(rule, monkeypatch):
    """Every column's edge vector equals the host builder's, bit for bit (with the ``max_adaptive_nbins`` keyword the fit adds)."""
    monkeypatch.setenv("MLFRAME_PARTITION_EDGES_DEVICE", "1")
    arr = _frame()
    kw = {"partition": "quantile", "count_rule": rule, "nbins_cap": 48, "fixed_nbins": 10, "max_adaptive_nbins": 256}
    got = M.partition_edges_device(arr, kw)
    ref = per_feature_edges(arr, y=None, method="partition", **kw)
    assert got is not None and len(got) == len(ref)
    for j, (a, b) in enumerate(zip(got, ref)):
        assert np.array_equal(np.asarray(a), np.asarray(b)), j


def test_column_major_frame_gives_same_edges(monkeypatch):
    """A column-major frame (columns contiguous, as the fit stacks them) gives the edges of the row-major one."""
    monkeypatch.setenv("MLFRAME_PARTITION_EDGES_DEVICE", "1")
    arr = _frame()
    kw = {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10}
    a = M.partition_edges_device(arr, kw)
    b = M.partition_edges_device(np.asfortranarray(arr), kw)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_declines_other_recipes(monkeypatch):
    """A data-dependent count rule, a non-float32 frame, a non-finite frame and unknown keywords are left to the host builder."""
    monkeypatch.setenv("MLFRAME_PARTITION_EDGES_DEVICE", "1")
    arr = _frame()
    base = {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10}
    assert M.partition_edges_device(arr, {**base, "count_rule": "freedman_diaconis"}) is None
    assert M.partition_edges_device(arr.astype(np.float64), base) is None
    assert M.partition_edges_device(arr, {**base, "extra": 1}) is None
    bad = arr.copy()
    bad[3, 0] = np.nan
    assert M.partition_edges_device(bad, base) is None


def test_device_codes_equal_host_kernel(monkeypatch):
    """The device codes equal ``_searchsorted_2d_right_njit_parallel``'s for every column, edges taken from the host builder, in int8 and int16, row- and column-major."""
    from mlframe.feature_selection.filters.discretization import _partition_codes_gpu as C
    from mlframe.feature_selection.filters.discretization._kernels import _searchsorted_2d_right_njit_parallel

    monkeypatch.setenv("MLFRAME_PARTITION_CODES_DEVICE", "1")
    arr = _frame()
    kw = {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10}
    edges = per_feature_edges(arr, y=None, method="partition", **kw)
    width = max(int(e.size) for e in edges)
    padded = np.full((width, arr.shape[1]), np.inf)
    for j, e in enumerate(edges):
        padded[: e.size, j] = e
    for dt in (np.int8, np.int16):
        ref = np.empty(arr.shape, dtype=dt)
        _searchsorted_2d_right_njit_parallel(padded, arr, ref)
        for frame in (arr, np.asfortranarray(arr)):
            got = C.partition_codes_device(frame, edges, dt)
            assert got is not None and got.dtype == dt and np.array_equal(got, ref)
    bad = arr.copy()
    bad[7, 2] = np.inf
    assert C.partition_codes_device(bad, edges, np.int8) is None


def test_twins_leave_no_cached_blocks_in_the_pool(monkeypatch):
    """After a call the pool holds no sizeable cached free blocks: on Windows every cached device block is host commit, and a 500000-row fit was killed for it."""
    import cupy as cp

    from mlframe.feature_selection.filters.discretization import _partition_codes_gpu as C

    monkeypatch.setenv("MLFRAME_PARTITION_EDGES_DEVICE", "1")
    monkeypatch.setenv("MLFRAME_PARTITION_CODES_DEVICE", "1")
    arr = np.random.default_rng(3).standard_normal((60000, 200)).astype(np.float32)
    kw = {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10}
    edges = M.partition_edges_device(arr, kw)
    assert edges is not None
    assert cp.get_default_memory_pool().free_bytes() < (64 << 20)
    assert C.partition_codes_device(arr, edges, np.int8) is not None
    assert cp.get_default_memory_pool().free_bytes() < (64 << 20)


def test_fused_codes_equal_host_kernel_and_upload_the_frame_once(monkeypatch):
    """The codes made beside the edges equal the host kernel's for every column (plain columns from the fused pass, the others from the second pass), and the plain columns go up once."""
    import cupy as cp

    from mlframe.feature_selection.filters.discretization import _discretization_dataset as DD
    from mlframe.feature_selection.filters.discretization._kernels import _searchsorted_2d_right_njit_parallel

    monkeypatch.setenv("MLFRAME_PARTITION_CODES_DEVICE", "1")
    monkeypatch.setenv("MLFRAME_PARTITION_EDGES_DEVICE", "1")
    rng = np.random.default_rng(3)
    n = 20000
    plain = rng.standard_normal((n, 6)).astype(np.float32)
    arr = np.ascontiguousarray(np.concatenate([plain, _frame(n)[:, 2:5]], axis=1))  # six continuous columns, then integer, binary and constant ones
    kw = {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10}
    fused: dict = {}
    edges = M.partition_edges_device(arr, kw, fused)
    assert edges is not None and fused["done"][:6].all() and not fused["done"][6:].any()
    width = max(int(e.size) for e in edges)
    padded = np.full((width, arr.shape[1]), np.inf)
    for j, e in enumerate(edges):
        padded[: e.size, j] = e
    ref = np.empty(arr.shape, dtype=np.int8)
    _searchsorted_2d_right_njit_parallel(padded, arr, ref)
    uploads = []
    orig = cp.asarray

    def spy(a, *x, **k):
        """Record float32 frame uploads."""
        if isinstance(a, np.ndarray) and a.dtype == np.float32 and a.size >= n:
            uploads.append(a.size)
        return orig(a, *x, **k)

    monkeypatch.setattr(cp, "asarray", spy)
    got = DD._codes_with_fused(arr, edges, np.int8, fused)
    assert got is not None and np.array_equal(got, ref)
    assert sum(uploads) == n * 3, f"only the three non-plain columns go up again, got {uploads}"


@pytest.mark.parametrize("pinned", [True, False])
def test_fused_codes_reuse_one_staging_buffer_across_blocks(pinned, monkeypatch):
    """Over several column blocks (some with non-plain columns, so their code blocks are narrower) the fused codes equal the host kernel's, through one page-locked buffer per call or,
    without page-locked memory, the pageable copy."""
    from mlframe.feature_selection.filters.discretization._kernels import _searchsorted_2d_right_njit_parallel

    monkeypatch.setenv("MLFRAME_PARTITION_EDGES_DEVICE", "1")
    monkeypatch.setattr(M, "fit_items", lambda *a, **k: 4)  # blocks of four columns
    made: list = []
    real = M._codes_staging
    monkeypatch.setattr(M, "_codes_staging", lambda n, w: (made.append((n, w)), real(n, w) if pinned else None)[1])
    rng = np.random.default_rng(8)
    n = 20000
    arr = np.ascontiguousarray(np.concatenate([rng.standard_normal((n, 5)).astype(np.float32), _frame(n)[:, 2:4], rng.standard_normal((n, 4)).astype(np.float32)], axis=1))
    kw = {"partition": "quantile", "count_rule": "rice_capped", "nbins_cap": 48, "fixed_nbins": 10}
    fused: dict = {}
    edges = M.partition_edges_device(arr, kw, fused)
    assert edges is not None and made == [(n, 4)]
    done = fused["done"]
    assert done[:5].all() and not done[5:7].any() and done[7:].all()
    width = max(int(e.size) for e in edges)
    padded = np.full((width, arr.shape[1]), np.inf)
    for j, e in enumerate(edges):
        padded[: e.size, j] = e
    ref = np.empty(arr.shape, dtype=np.int8)
    _searchsorted_2d_right_njit_parallel(padded, arr, ref)
    assert np.array_equal(fused["codes"][:, done], ref[:, done])
