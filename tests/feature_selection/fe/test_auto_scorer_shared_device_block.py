"""The resample block is built once on the device and shared; tail dependence reads it in place and gives the host kernel's values."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _orth_auto_scorer_fe as auto
from mlframe.feature_selection.filters import _tail_dependence_gpu as tail_gpu
from mlframe.feature_selection.filters._orthogonal_tail_dependence_fe import tail_dependence_columns


def _block(n: int, k: int, seed: int):
    """An ``(n, k)`` float32 block with ties and a target that shares the extremes of some columns."""
    rng = np.random.default_rng(seed)
    y = rng.standard_normal(n)
    cols = [y + 0.3 * rng.standard_normal(n), np.round(rng.standard_normal(n), 1), rng.standard_normal(n), np.where(np.abs(y) > 1.8, y, 0.0) + 0.05 * rng.standard_normal(n)]
    cols += [rng.standard_normal(n) for _ in range(k - len(cols))]
    return np.ascontiguousarray(np.stack(cols, axis=1).astype(np.float32)), y


def test_device_block_is_the_transposed_block(monkeypatch):
    """The block uploaded as it is and transposed on the device equals the host transpose, element for element."""
    monkeypatch.setattr(tail_gpu, "use_device", lambda n_rows, **_: True)
    block, _ = _block(20000, 6, seed=1)
    dev = auto._device_block(block)
    assert dev is not None
    assert dev.shape == (6, 20000)
    np.testing.assert_array_equal(cp.asnumpy(dev), np.ascontiguousarray(block.T))


def test_tail_dependence_from_a_device_block_equals_the_host_value(monkeypatch):
    """Reading the shared device block in place, and fetching it back when the device path is not taken, both give the host kernel's value."""
    block, y = _block(20000, 6, seed=2)
    rows = np.ascontiguousarray(block.T)
    monkeypatch.setattr(tail_gpu, "use_device", lambda n_rows, **_: False)
    want = tail_dependence_columns(rows, y)
    assert (want > 0).any() and (want == 0).any(), "the data must exercise a positive and a zero value"
    dev = cp.asarray(rows)
    np.testing.assert_array_equal(tail_dependence_columns(None, y, device_block=dev), want)  # host kernel on a block fetched from the device
    monkeypatch.setattr(tail_gpu, "use_device", lambda n_rows, **_: True)
    np.testing.assert_array_equal(tail_dependence_columns(None, y, device_block=dev), want)  # device kernel reading the block in place


def test_gathered_block_equals_the_per_column_take_over_several_groups(monkeypatch):
    """The resample cut of 150 stored columns (three gather groups, the last partial) equals taking each column on its own."""
    import cupy as cp

    from mlframe.feature_selection.filters import _fe_frame_device_store as store
    from mlframe.feature_selection.filters import _orth_auto_scorer_fe as A

    rng = np.random.default_rng(0)
    cols = [cp.asarray(rng.standard_normal(3000).astype(np.float32)) for _ in range(150)]
    monkeypatch.setattr(store, "frame_columns", lambda columns, dt, tags, lookup_only=False, **_kwargs: cols)
    monkeypatch.setattr(A, "_device_block_wanted", lambda n: True)
    idx = rng.integers(0, 3000, 500)
    got = A._gathered_device_block([None] * 150, [object()] * 150, idx)
    assert got is not None and tuple(got.shape) == (150, 500)
    want = np.stack([cp.asnumpy(c)[idx] for c in cols])
    np.testing.assert_array_equal(cp.asnumpy(got), want)


def test_gather_rows_helper_matches_per_column_indexing_with_and_without_out():
    """``gather_rows`` over 130 columns (three groups) equals indexing each column, into its own array and into a given one."""
    import cupy as cp

    from mlframe.feature_selection.filters._device_blocks import gather_rows

    rng = np.random.default_rng(1)
    cols = [cp.asarray(rng.standard_normal(900).astype(np.float32)) for _ in range(130)]
    idx = rng.integers(0, 900, 200)
    want = np.stack([cp.asnumpy(c)[idx] for c in cols])
    np.testing.assert_array_equal(cp.asnumpy(gather_rows(cp, cols, cp.asarray(idx))), want)
    out = cp.zeros((130, 200), dtype=cp.float32)
    assert gather_rows(cp, cols, cp.asarray(idx), out) is out
    np.testing.assert_array_equal(cp.asnumpy(out), want)
