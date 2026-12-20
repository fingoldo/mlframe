"""The row-tiled one-byte gather of the order-1 maxT floor gives the scaled codes and bin counts of the per-row kernel, and the floor statistics built on it are unchanged."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _permutation_null as PN
from mlframe.feature_selection.filters._order1_scaled_bytes import order1_scaled_bytes_njit


def _matrix(seed: int, n: int, p: int, dtype):
    """Codes of mixed bin counts (2..20) in a one-byte matrix, the bin counts beside."""
    rng = np.random.default_rng(seed)
    nbs = rng.integers(2, 21, size=p).astype(np.int64)
    data = np.empty((n, p), dtype=dtype)
    for j in range(p):
        data[:, j] = rng.integers(0, nbs[j], size=n)
    return data, nbs


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
@pytest.mark.parametrize("n,p,ny", [(1, 3, 2), (63, 70, 2), (65, 129, 3), (1000, 200, 5), (4097, 64, 2)])
def test_bytes_kernel_equals_the_row_kernel(dtype, n, p, ny):
    """Same scaled codes and counts as ``_order1_scaled_flat_njit`` for ragged tiles and row blocks, no column flagged."""
    data, nbs = _matrix(n + p, n, p, dtype)
    cols = np.arange(p - 1, -1, -1, dtype=np.int64)[: max(1, p - 1)]
    nb = nbs[cols]
    k, max_nb = cols.shape[0], int(nb.max())
    ref_out, ref_cnt = np.empty(k * n, dtype=np.uint8), np.zeros((k, max_nb), dtype=np.int64)
    PN._order1_scaled_flat_njit(data, cols, np.int64(ny), np.int64(max_nb), ref_out, ref_cnt, np.empty(k, np.int64), np.empty(k, np.int64))
    out, cnt, bad = np.empty(k * n, dtype=np.uint8), np.zeros((k, max_nb), dtype=np.int64), np.zeros(k, dtype=np.bool_)
    order1_scaled_bytes_njit(data, cols, nb, np.int64(ny), np.int64(128 if np.dtype(dtype).kind == "i" else 256), out, cnt, bad)
    np.testing.assert_array_equal(out, ref_out)
    np.testing.assert_array_equal(cnt, ref_cnt)
    assert not bad.any()


@pytest.mark.parametrize("value", [-1, 25, "nb"])
def test_a_code_outside_its_bins_is_flagged_and_raises(value):
    """A negative code, one past the bins, or one equal to the bin count flags its column only, and the floor statistics raise with the column's extremes."""
    data, nbs = _matrix(7, 500, 10, np.int8)
    bad_value = int(nbs[4]) if value == "nb" else value
    data[123, 4] = bad_value
    out, cnt, bad = np.empty(10 * 500, dtype=np.uint8), np.zeros((10, int(nbs.max())), dtype=np.int64), np.zeros(10, dtype=np.bool_)
    order1_scaled_bytes_njit(data, np.arange(10, dtype=np.int64), nbs, np.int64(2), np.int64(128), out, cnt, bad)
    assert list(np.flatnonzero(bad)) == [4]
    y = np.zeros((500, 1), dtype=np.int8)
    y[::2] = 1
    full = np.hstack([data, y])
    with pytest.raises(ValueError, match=rf"column 4 holds codes in \[{min(0, bad_value)}, {max(int(data[:, 4].max()), bad_value)}\]"):
        PN._order1_candidate_stats_flat(full, np.append(nbs, 2), np.arange(10), 10, 2, 1 / 500, 500, 2, True, np.uint8)


def test_the_floor_statistics_take_the_bytes_kernel_and_match_the_wide_matrix(monkeypatch):
    """``_order1_candidate_stats_flat`` on an int8 matrix runs the bytes kernel and returns what the same codes as int16 give through the row kernel."""
    data, nbs = _matrix(11, 3000, 150, np.int8)
    calls = []
    import mlframe.feature_selection.filters._order1_scaled_bytes as B

    real = B.order1_scaled_bytes_njit

    def _spy(*a):
        """Count the bytes-kernel launches."""
        calls.append(1)
        return real(*a)

    monkeypatch.setattr(B, "order1_scaled_bytes_njit", _spy)
    nbs[-1] = 3
    data[:, -1] = data[:, -1] % 3
    got = PN._order1_candidate_stats_flat(data, nbs, np.arange(150), 149, 3, 1 / 3000, 3000, 3, True, np.uint8)
    ref = PN._order1_candidate_stats_flat(data.astype(np.int16), nbs, np.arange(150), 149, 3, 1 / 3000, 3000, 3, True, np.uint8)
    assert calls == [1]
    np.testing.assert_array_equal(got[0], ref[0])
    assert got[1:] == ref[1:]
