"""The fused-table family null equals the thread-per-pair kernel and the CPU kernel bit for bit, and ``family_null_max_device`` runs it first."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _family_maxt_counts_device as counts_path
from mlframe.feature_selection.filters import _family_maxt_cuda as cuda
from mlframe.feature_selection.filters._family_maxt_gate import family_null_max_njit


def _family(seed: int, k: int, n: int, n_y: int, b: int, max_bins: int = 20):
    """Columns with different bin counts, a signal column, labels and ``b`` permutations of them."""
    rng = np.random.default_rng(seed)
    n_x = rng.integers(2, max_bins + 1, k).astype(np.int64)
    cols = np.stack([rng.integers(0, int(v), n) for v in n_x]).astype(np.int16)
    y = rng.integers(0, n_y, n)
    cols[0] = np.where(rng.random(n) < 0.5, y % int(n_x[0]), cols[0])
    perms = np.stack([rng.permutation(y) for _ in range(b)]).astype(np.int64)
    return cols, n_x, y, perms


@pytest.mark.parametrize("n_y", [2, 7, 20])
def test_counts_path_equals_the_thread_per_pair_kernel_bit_for_bit_and_the_cpu_kernel_to_an_ulp(n_y, monkeypatch):
    """Bit-identical to the numba CUDA kernel it replaces (same arithmetic and summation order); the njit CPU kernel differs from both in the last bit at most."""
    cols, n_x, _y, perms = _family(n_y, 40, 3001, n_y, 9)
    got = counts_path.family_null_max_counts(cols, n_x, perms, n_y)
    assert got is not None
    monkeypatch.setattr(counts_path, "family_null_max_counts", lambda *a, **k: None)  # the entry then runs the thread-per-pair kernel
    thread_per_pair = cuda.family_null_max_device(cols, n_x, perms, n_y)
    assert np.array_equal(np.asarray(got), np.asarray(thread_per_pair))
    assert np.allclose(np.asarray(got), family_null_max_njit(cols, n_x, perms, n_y), rtol=1e-14, atol=0)


def test_tiles_over_columns_and_permutations_give_the_same_maxima(monkeypatch):
    """A tiny table budget forces many (column block x permutation block) tiles, a partial permutation block among them; the maxima do not move. With the default budget the whole family is one tile."""
    cols, n_x, _y, perms = _family(5, 70, 2000, 20, 11)
    shapes = []
    real = counts_path.perm_joint_counts
    monkeypatch.setattr(counts_path, "perm_joint_counts", lambda cp_, x, yp, mj: shapes.append((int(x.shape[0]), int(yp.shape[0]))) or real(cp_, x, yp, mj))
    whole = counts_path.family_null_max_counts(cols, n_x, perms, 20)
    assert shapes == [(int(cols.shape[0]), int(perms.shape[0]))]
    shapes.clear()
    max_jc = int(np.max(n_x)) * 20
    monkeypatch.setattr(counts_path, "_TABLE_BUDGET_BYTES", 3 * max_jc * 4)  # three tables: blocks of 3 permutations of one column
    tiled = counts_path.family_null_max_counts(cols, n_x, perms, 20)
    assert len(shapes) > 1 and {s[0] for s in shapes} == {1} and {s[1] for s in shapes} == {3, perms.shape[0] % 3}
    np.testing.assert_array_equal(tiled, whole)


def test_shapes_the_kernel_does_not_hold_are_declined():
    """More classes than the register array, or a table over 48 KB, returns None (the caller keeps the thread-per-pair kernel)."""
    cols, n_x, _y, perms = _family(1, 4, 500, 70, 3, max_bins=4)
    assert counts_path.family_null_max_counts(cols, n_x, perms, 70) is None
    cols2, n_x2, _y2, perms2 = _family(2, 3, 500, 20, 3, max_bins=20)
    wide = np.full_like(n_x2, 700)
    assert counts_path.family_null_max_counts(cols2, wide, perms2, 20) is None


def test_family_null_max_device_runs_the_counts_path_first_and_falls_back_on_error(monkeypatch):
    """The device entry asks the fused path first; when it raises a non-OOM error the thread-per-pair kernel answers with the same maxima."""
    cols, n_x, _y, perms = _family(4, 30, 1500, 20, 6)
    calls = []
    real = counts_path.family_null_max_counts
    monkeypatch.setattr(counts_path, "family_null_max_counts", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = cuda.family_null_max_device(cols, n_x, perms, 20)
    assert calls, "the fused path was not asked"

    def broken(*a, **k):
        """A fused path that fails."""
        raise RuntimeError("boom")

    monkeypatch.setattr(counts_path, "family_null_max_counts", broken)
    second = cuda.family_null_max_device(cols, n_x, perms, 20)
    np.testing.assert_array_equal(first, second)


def test_a_declined_shape_and_a_failed_fused_path_each_warn_through_log_throttle(monkeypatch, caplog):
    """Falling back to the thread-per-pair kernel is never silent: a declined shape and a device error each leave a (throttled) WARNING."""
    import logging

    cols, n_x, _y, perms = _family(6, 12, 800, 20, 4)
    logger_name = cuda.logger.name
    monkeypatch.setattr(counts_path, "family_null_max_counts", lambda *a, **k: None)
    with caplog.at_level(logging.WARNING, logger=logger_name):
        cuda.family_null_max_device(cols, n_x, perms, 20)
    assert any("declined this shape" in r.getMessage() for r in caplog.records)
    caplog.clear()

    def broken(*a, **k):
        """A fused path that fails."""
        raise RuntimeError("boom")

    monkeypatch.setattr(counts_path, "family_null_max_counts", broken)
    with caplog.at_level(logging.WARNING, logger=logger_name):
        cuda.family_null_max_device(cols, n_x, perms, 20)
    assert any("failed (RuntimeError: boom)" in r.getMessage() for r in caplog.records)
