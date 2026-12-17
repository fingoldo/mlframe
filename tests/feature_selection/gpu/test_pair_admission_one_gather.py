"""The pair-admission blocks gather their candidate columns from the resident code matrix in one fancy index (every block a column slice of it) and the grouped CMI takes that joined matrix
as it is: the verdicts equal the per-block route's exactly, and the grouped CMI of a joined matrix equals that of the separate group matrices."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters._fe_batched_cmi_groups import batched_cmi_groups_gpu
from mlframe.feature_selection.filters._mrmr_fe_step import _pair_admission_batch as A


def _data(n, dtype, seed=11):
    """A host code matrix of seven columns of small cardinalities, its labels, and overlapping blocks with a shared support."""
    rng = np.random.default_rng(seed)
    data = np.stack([rng.integers(0, k, size=n) for k in (2, 3, 5, 8, 4, 6, 7)], axis=1).astype(dtype)
    y = rng.integers(0, 2, size=n).astype(np.int64)
    blocks = [(0, [1, 2, 3], [1, 2, 3]), (0, [3, 4], [4, 5]), (5, [1, 6], [6, 7]), (2, [6], [8])]
    return data, y, blocks


class _Counting:
    """The resident code matrix behind ``view[:, cols]``, counting the list gathers."""

    def __init__(self, dev):
        self.dev = dev
        self.gathers = 0

    def __getitem__(self, key):
        """``dev[key]``; a list of columns counts as one gather."""
        if isinstance(key[1], list):
            self.gathers += 1
        return self.dev[key]


@pytest.mark.parametrize("dtype", [np.int64, np.int32, np.uint8, np.int8])
def test_verdicts_equal_the_per_block_route_with_one_candidate_gather(dtype):
    """Every block's verdict equals :func:`_block_verdicts` of that block; the candidates come from one gather (plus the one of the bound columns), not one a block."""
    data, y, blocks = _data(5000, dtype)
    view = _Counting(cp.asarray(data))
    got = A._verdicts_for_blocks(view, data, y, blocks)
    assert view.gathers == 2  # the joined candidates and the union of the bound columns
    assert len(got) == len(blocks)
    for (z_col, cols, seeds), g in zip(blocks, got):
        want = A._block_verdicts(view.dev, data, cols, y, z_col, A._support_column(view.dev, z_col), seeds)
        for a, b in zip(g, want):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("dtype", [np.int64, np.int16, np.uint8])
def test_a_joined_matrix_equals_the_separate_groups(dtype):
    """``joined`` gives the CMI and the occupied-cell counts of the same groups passed one matrix each."""
    data, y, blocks = _data(3000, dtype, seed=3)
    dev = cp.asarray(data)
    flat = [c for _z, cols, _s in blocks for c in cols]
    joined = dev[:, flat]
    groups, sep, at = [], [], 0
    for z_col, cols, _s in blocks:
        z = cp.ascontiguousarray(dev[:, z_col]).astype(cp.int64)
        kz = int(data[:, z_col].max()) + 1
        groups.append((joined[:, at : at + len(cols)], z, kz))
        sep.append((dev[:, cols], z, kz))
        at += len(cols)
    kx = int(data.max()) + 1
    got = batched_cmi_groups_gpu(groups, y, kx, 2, return_cards=True, joined=joined)
    want = batched_cmi_groups_gpu(sep, y, kx, 2, return_cards=True)
    assert len(got) == len(want) == len(blocks)
    for g, w in zip(got, want):
        for a, b in zip(g, w):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
