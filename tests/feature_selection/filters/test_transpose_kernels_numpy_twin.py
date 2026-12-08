"""The two tiled transposes (``_transpose_blocked`` of the v3 gate and ``_transpose_into`` of the pair-family stack) copy ``src`` transposed, with or without the interpreter's one-copy replacement bound in their place."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _family_maxt_stack as stack
from mlframe.feature_selection.filters.info_theory import _batch_kernels_v3 as v3


@pytest.mark.parametrize("shape", [(5, 3), (130, 70), (64, 64), (200, 129)])
def test_transpose_blocked_is_the_plain_transpose(shape):
    """``dst[k, r] = src[r, k]`` for shapes below, at and past the 64-tile edge."""
    rng = np.random.default_rng(0)
    src = rng.integers(0, 100, shape).astype(np.int8)
    dst = np.zeros((shape[1], shape[0]), dtype=np.int8)
    v3._transpose_blocked(src, dst)
    assert np.array_equal(dst, src.T)


@pytest.mark.parametrize("shape, at", [((5, 3), 0), ((130, 70), 4), ((64, 64), 0), ((200, 129), 11)])
def test_transpose_into_writes_the_block_at_the_row_offset_and_nothing_else(shape, at):
    """``dst[at + j, i] = src[i, j]`` into a wider destination: rows outside ``[at, at + w)`` stay untouched."""
    rng = np.random.default_rng(1)
    n, w = shape
    src = rng.integers(1, 100, shape).astype(np.int8)
    dst = np.zeros((at + w + 3, n), dtype=np.int8)
    stack._transpose_into(src, dst, at)
    assert np.array_equal(dst[at : at + w], src.T)
    assert not dst[:at].any() and not dst[at + w :].any()
