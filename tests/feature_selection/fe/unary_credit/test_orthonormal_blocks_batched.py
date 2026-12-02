"""The batched orthonormalisation of the candidate blocks of a design equals the host one per block, ranks included (zero, duplicated and proportional columns are dropped)."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def test_device_blocks_span_what_the_host_blocks_span_with_the_same_rank():
    """Five blocks of width 6, three of them rank deficient: the projector of every device block is the host's, and the column counts agree."""
    from mlframe.feature_selection.filters._unary_credit_design_gpu import _orthonormal_blocks, host_blocks
    from mlframe.feature_selection.filters._unary_credit_stats import orthonormal_block

    rng = np.random.default_rng(3)
    n, width, forms = 400, 6, 5
    blocks = rng.standard_normal((forms, n, width))
    blocks[1, :, 4] = blocks[1, :, 1]  # a duplicated column
    blocks[2, :, 3] = 0.0  # a zero column
    blocks[3, :, 2:] = blocks[3, :, :1] * np.arange(1, 5)[None, :]  # a rank-one tail
    device = host_blocks(_orthonormal_blocks(cp, cp.asarray(blocks)))
    for f in range(forms):
        host = orthonormal_block(blocks[f])
        assert device[f].shape == host.shape
        np.testing.assert_allclose(device[f].T @ device[f], np.eye(device[f].shape[1]), atol=1e-8)
        np.testing.assert_allclose(device[f] @ device[f].T, host @ host.T, atol=1e-8)
    assert [b.shape[1] for b in device] == [6, 5, 5, 2, 6]  # block 3: columns 2 to 5 are multiples of column 0, so with column 1 its span is two-dimensional
