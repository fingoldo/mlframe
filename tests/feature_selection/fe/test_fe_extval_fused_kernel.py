"""The one-launch external-validation candidate kernel reproduces the host njit materialisation cell for cell, NaN, inf and zeros included."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_materialise import _materialise_extval_njit
from mlframe.feature_selection.filters._gpu_resident_extval_fused import fused_extval_candidates


def _device_available():
    """True when a CUDA device answers."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _device_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("seed", [0, 1])
def test_fused_candidates_match_the_host_materialisation(seed):
    """Every (external factor, operand) column, with zeros, NaN and infinities in both operands, equals ``_materialise_extval_njit``."""
    rng = np.random.default_rng(seed)
    n, n_ext = 3000, 4
    pa = rng.normal(size=n)
    pa[::97] = 0.0
    pa[5], pa[7] = np.nan, np.inf
    ext = rng.normal(size=(n, n_ext))
    ext[::89, 0] = 0.0
    ext[11, 0], ext[3, n_ext - 1] = -np.inf, np.nan
    ops = np.arange(9, dtype=np.int64)
    host = np.empty((n, n_ext * ops.size), dtype=np.float64)
    _materialise_extval_njit(pa, ext, ops, host)
    dev = fused_extval_candidates(cp, cp.asarray(pa), cp.asarray(np.ascontiguousarray(ext.T)), cp.asarray(ops, dtype=cp.int32)).get()
    assert np.array_equal(dev, host, equal_nan=True)


@pytest.mark.skipif(not _device_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("seed", [0, 1])
def test_float32_candidates_follow_the_operand_type_and_match_the_host_to_float32_rounding(seed):
    """float32 operands run the float kernel (no read past the buffer): the output is float32 and every cell equals the double host cell rounded to float32, NaN and inf in the same cells."""
    rng = np.random.default_rng(seed)
    n, n_ext = 2000, 3
    pa = rng.normal(size=n).astype(np.float32)
    pa[::97] = 0.0
    pa[5], pa[7] = np.nan, np.inf
    ext = rng.normal(size=(n, n_ext)).astype(np.float32)
    ext[::89, 0] = 0.0
    ext[11, 0], ext[3, n_ext - 1] = -np.inf, np.nan
    ops = np.arange(9, dtype=np.int64)
    host = np.empty((n, n_ext * ops.size), dtype=np.float64)
    _materialise_extval_njit(pa.astype(np.float64), ext.astype(np.float64), ops, host)
    dev = fused_extval_candidates(cp, cp.asarray(pa), cp.asarray(np.ascontiguousarray(ext.T)), cp.asarray(ops, dtype=cp.int32))
    assert dev.dtype == cp.float32
    got = dev.get()
    want = host.astype(np.float32)
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.array_equal(np.isinf(got), np.isinf(want))
    finite = np.isfinite(want)
    np.testing.assert_allclose(got[finite], want[finite], rtol=1e-6, atol=0)


@pytest.mark.skipif(not _device_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kernel_name", ["fused_extval_candidates_from_columns", "fused_extval_candidates_tiled", "fused_extval_candidates_staged"])
@pytest.mark.parametrize("n, n_ext, n_ops", [(2500, 5, 9), (31, 1, 1), (1000, 43, 6), (70, 140, 1)])
def test_the_address_table_kernels_equal_the_stacked_kernel(dtype, kernel_name, n, n_ext, n_ops):
    """Separately allocated external columns read through their address table give the stacked kernel's matrix bit for bit, NaN, inf and zeros included: rows that are not a whole number of
    tiles, a column count that is not a whole number of output chunks, one op and nine."""
    from mlframe.feature_selection.filters import _gpu_resident_extval_fused as F

    build = getattr(F, kernel_name)
    rng = np.random.default_rng(4)
    pa = rng.normal(size=n).astype(dtype)
    pa[::97] = 0.0
    pa[5], pa[7] = np.nan, np.inf
    ext = rng.normal(size=(n_ext, n)).astype(dtype)
    ext[0, ::89] = 0.0
    ext[0, 11], ext[n_ext - 1, 3] = -np.inf, np.nan
    ops = cp.asarray(rng.permutation(9)[:n_ops], dtype=cp.int32)
    cols = [cp.asarray(row.copy()) for row in ext]  # one allocation per column, as the resident operands are
    by_address = build(cp, cp.asarray(pa), cols, ops).get()
    stacked = fused_extval_candidates(cp, cp.asarray(pa), cp.asarray(ext), ops).get()
    assert by_address.dtype == stacked.dtype == dtype
    assert np.array_equal(by_address, stacked, equal_nan=True)


@pytest.mark.skipif(not _device_available(), reason="needs a CUDA device")
def test_cycling_through_more_lists_than_the_memo_keeps_never_stacks(monkeypatch):
    """A pass that cycles through more external lists than the memo keeps builds no stacked copy; a repeated list object reads its columns from the memo without a new lookup; the
    candidates equal the per-column cupy route."""
    from mlframe.feature_selection.filters import _gpu_resident_extval as ev
    from mlframe.feature_selection.filters._fe_resident_operands import resident_operand

    ev._EXT_COLUMNS.clear()
    rng = np.random.default_rng(5)
    n = 3000
    pool = [rng.normal(size=n).astype(np.float32) for _ in range(12)]
    lists = [[pool[(i + j) % 12] for j in range(3)] for i in range(ev._EXT_COLUMNS_MAX + 2)]
    pa = cp.asarray(rng.normal(size=n).astype(np.float32))
    ops = np.arange(9)
    stacks, lookups = [], []
    real_stack, real_ops = cp.stack, ev._resident_operands_of
    monkeypatch.setattr(cp, "stack", lambda *a, **k: (stacks.append(1), real_stack(*a, **k))[1])
    monkeypatch.setattr(ev, "_resident_operands_of", lambda *a: (lookups.append(1), real_ops(*a))[1])
    fused = [ev._candidate_matrix(cp, pa, pbl, ops, n, 9, resident_operand) for pbl in lists + lists[-1:]]
    assert stacks == [] and len(lookups) == len(lists)  # the last list repeated: no second lookup
    monkeypatch.setenv("MLFRAME_EXTVAL_FUSED", "0")
    assert len(fused) == len(lists) + 1 and lists
    for pbl, got in zip(lists, fused):
        assert cp.array_equal(got, ev._candidate_matrix(cp, pa, pbl, ops, n, 9, resident_operand), equal_nan=True)
