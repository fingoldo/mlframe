"""The min and max of chosen columns of a device code matrix come from one launch read in place, equal to a gather and two reductions, and leave the arrival counters zeroed."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
if cp.cuda.runtime.getDeviceCount() < 1:
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters import _column_bounds_gpu as B


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("n,k,u", [(1, 3, 1), (999, 40, 7), (100000, 300, 129), (5000, 70, 70)])
def test_bounds_equal_the_gather_reductions(n, k, u, dtype):
    """Random codes with negative values where the type has them: the bounds equal ``m[:, cols].min / max`` for unsorted and repeated columns."""
    rng = np.random.default_rng(n + k + u)
    info = np.iinfo(dtype)
    host = rng.integers(max(info.min, -100), min(info.max, 120), (n, k)).astype(dtype)
    m = cp.asarray(host)
    cols = list(rng.integers(0, k, u))
    got = B.column_bounds(cp, m, cols)
    assert got is not None and got.dtype == np.int64 and got.shape == (2, u)
    assert np.array_equal(got[0], host[:, cols].min(axis=0).astype(np.int64))
    assert np.array_equal(got[1], host[:, cols].max(axis=0).astype(np.int64))
    tiles = (u + 31) // 32
    from mlframe.feature_selection.filters._zeroed_workspace import zeroed_workspace

    assert int(zeroed_workspace(cp, "column_bounds_arrivals", tiles, np.uint32)[:tiles].sum()) == 0


def test_a_column_view_with_a_row_pitch_is_read_in_place():
    """A column slice of a wider matrix (row pitch above its width) gives the bounds of its own columns; a transposed view is declined."""
    rng = np.random.default_rng(5)
    host = rng.integers(-50, 50, (3000, 20)).astype(np.int16)
    m = cp.asarray(host)
    got = B.column_bounds(cp, m[:, 5:15], [0, 9, 3])
    assert np.array_equal(got, np.stack([host[:, 5:15][:, [0, 9, 3]].min(axis=0), host[:, 5:15][:, [0, 9, 3]].max(axis=0)]).astype(np.int64))
    assert B.column_bounds(cp, m.T, [0]) is None
    assert B.column_bounds(cp, m.astype(cp.float32), [0]) is None
    assert B.column_bounds(cp, m, []) is None


def test_the_admission_pass_takes_its_bounds_from_one_launch(monkeypatch):
    """``_union_bounds`` of the pair-admission pass reads the resident codes through ``column_bounds`` (also through the column map of ``_ResidentColumns``) and matches the gather."""
    from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as P

    calls = []
    real = B.column_bounds
    monkeypatch.setattr(B, "column_bounds", lambda *a: (calls.append(len(a[2])), real(*a))[1])
    rng = np.random.default_rng(9)
    host = rng.integers(0, 12, (4000, 30)).astype(np.int8)
    dev = cp.asarray(host)
    union = [2, 7, 11, 29]
    want = np.stack([host[:, union].min(axis=0), host[:, union].max(axis=0)]).astype(np.int64)
    assert np.array_equal(P._union_bounds(cp, dev, union), want)
    resident = P._ResidentColumns(cp.ascontiguousarray(dev[:, union]), {c: i for i, c in enumerate(union)})
    assert np.array_equal(P._union_bounds(cp, resident, union), want)
    assert calls == [4, 4]
