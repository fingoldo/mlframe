"""Version 5 of the byte-code shared joint histogram (four columns a thread from one 32-bit load) counts what version 4 counts, runs where the columns form aligned words, and leaves the rest to version 4."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_batched_mi_cmi_hist as hist


def _spied_kernels(monkeypatch):
    """Wrap the byte-code kernels so a test sees which index ran; returns the list of indices launched."""
    real = hist._get_batched_joint_hist_u8_kernels()
    ran = []

    def wrap(i, k):
        """The kernel ``k`` that records its index ``i`` before launching."""
        return lambda *a, **kw: ran.append(i) or k(*a, **kw)

    monkeypatch.setattr(hist, "_BATCHED_JOINT_HIST_U8_KERNELS", tuple(wrap(i, k) for i, k in enumerate(real)))
    return ran


def _counts(monkeypatch, X, b, kx, kb, variant):
    """Host counts of ``_batched_joint_counts2`` under ``MLFRAME_HIST_SMEM_VARIANT=variant``."""
    monkeypatch.setenv("MLFRAME_HIST_SMEM_VARIANT", variant)
    return cp.asnumpy(hist._batched_joint_counts2(X, b, kx, kb))


@pytest.mark.parametrize(
    "n,k,kx,kb",
    [(30000, 2000, 10, 20), (5003, 8, 16, 16), (20011, 36, 6, 2), (3000, 128, 12, 9), (1, 4, 3, 2), (70001, 44, 2, 2)],
)
def test_v5_counts_equal_v4(monkeypatch, n, k, kx, kb):
    """Ragged row chunks and column tiles, a single row, up to the 256-cell byte-code limit: the counts of version 4 and of a bincount, and version 5 is the kernel that ran."""
    r = np.random.default_rng(n + k)
    X = cp.asarray(r.integers(0, kx, (n, k)).astype(np.uint8))
    b = cp.asarray(r.integers(0, kb, n).astype(np.int64))
    want = _counts(monkeypatch, X, b, kx, kb, "v4")
    ran = _spied_kernels(monkeypatch)
    got = _counts(monkeypatch, X, b, kx, kb, "v5")
    assert ran == [6], f"version 5 did not run: {ran}"
    np.testing.assert_array_equal(got, want)
    Xh, bh = cp.asnumpy(X).astype(np.int64), cp.asnumpy(b)
    col = k // 2
    np.testing.assert_array_equal(got[col], np.bincount(Xh[:, col] * kb + bh, minlength=kx * kb))


@pytest.mark.parametrize("k", [3, 6, 37])
def test_columns_that_do_not_form_words_take_v4(monkeypatch, k):
    """A column count that is not a multiple of 4 (or a tile under 4 columns) runs version 4, with the same counts."""
    r = np.random.default_rng(k)
    X = cp.asarray(r.integers(0, 10, (4000, k)).astype(np.uint8))
    b = cp.asarray(r.integers(0, 3, 4000).astype(np.int64))
    want = _counts(monkeypatch, X, b, 10, 3, "v4")
    ran = _spied_kernels(monkeypatch)
    got = _counts(monkeypatch, X, b, 10, 3, "v5")
    assert ran == [5]
    np.testing.assert_array_equal(got, want)


def test_unaligned_view_takes_v4(monkeypatch):
    """A row block that starts one byte into its buffer cannot be read as aligned words: version 4 runs it."""
    r = np.random.default_rng(1)
    flat = cp.asarray(r.integers(0, 5, 4001 * 8).astype(np.uint8))
    X = flat[1 : 1 + 4000 * 8].reshape(4000, 8)
    assert X.data.ptr % 4 == 1 and X.flags.c_contiguous
    b = cp.asarray(r.integers(0, 4, 4000).astype(np.int64))
    want = _counts(monkeypatch, X, b, 5, 4, "v4")
    ran = _spied_kernels(monkeypatch)
    got = _counts(monkeypatch, X, b, 5, 4, "v5")
    assert ran == [5]
    np.testing.assert_array_equal(got, want)
