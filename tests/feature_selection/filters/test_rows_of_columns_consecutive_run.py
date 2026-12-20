"""``rows_of_columns`` copies a run of consecutive matrix columns with the lookup-free kernel and gives ``np.stack``'s values in every layout."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters import _fast_host_ops as F


def _matrix(n=3000, p=90, seed=0):
    """A row-major float32 matrix."""
    return np.random.default_rng(seed).standard_normal((n, p), dtype=np.float32)


def test_consecutive_columns_take_the_run_kernel(monkeypatch):
    """Columns 10..49 of a matrix are copied by ``_tiled_transpose_run_njit`` (not the indexed kernel) and equal the stack."""
    M = _matrix()
    used = []
    real_run, real_idx = F._tiled_transpose_run_njit, F._tiled_transpose_rows_inner
    monkeypatch.setattr(F, "_tiled_transpose_run_njit", lambda *a: used.append("run") or real_run(*a))
    monkeypatch.setattr(F, "_tiled_transpose_rows_inner", lambda *a: used.append("indexed") or real_idx(*a))
    cols = [M[:, j] for j in range(10, 50)]
    np.testing.assert_array_equal(F.rows_of_columns(cols), np.stack(cols))
    assert used == ["run"]


def test_other_layouts_keep_their_values():
    """Shuffled columns, a gap, columns of two matrices interleaved, a contiguous column among them and fewer than eight columns all equal ``np.stack``."""
    M, N = _matrix(seed=1), _matrix(seed=2)
    rng = np.random.default_rng(3)
    cases = [
        [M[:, j] for j in rng.permutation(90)[:40]],
        [M[:, j] for j in [*range(0, 20), *range(21, 40)]],
        [(M if t % 2 else N)[:, t] for t in range(30)],
        [*[M[:, j] for j in range(0, 12)], np.ascontiguousarray(N[:, 5]), *[M[:, j] for j in range(12, 24)]],
        [M[:, j] for j in range(3, 8)],
        [M[:, j] for j in range(70, 90)],
    ]
    for cols in cases:
        np.testing.assert_array_equal(F.rows_of_columns(cols), np.stack(cols))
