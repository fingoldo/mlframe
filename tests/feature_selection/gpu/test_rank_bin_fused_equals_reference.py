"""The fused rank-bin kernel gives the integer codes of the cupy-chain reference, ties, NaNs, constants and signed zeros included."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_resident_rank_bin as rb


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shape_bins", [(1000, 7, 10), (5003, 12, 20), (97, 6, 12), (10, 6, 20)])
def test_fused_rank_codes_equal_reference(dtype, shape_bins):
    """Every column type (tie-free, many ties, constant, NaN-holding, signed zeros) and sizes below and above the bin count give identical codes."""
    n, k, nb = shape_bins
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n, k)).astype(dtype)
    X[:, 1] = np.round(X[:, 1] * 3) / 3
    X[:, 2] = 1.0
    X[rng.random(n) < 0.1, 3] = np.nan
    X[: min(5, n), 4] = -0.0
    X[min(5, n) : min(9, n), 4] = 0.0
    Xd = cp.asarray(X)
    assert bool(cp.array_equal(rb.rank_bin_codes_batch_gpu_resident(Xd, nb), rb.rank_bin_codes_batch_gpu_resident_reference(Xd, nb)))


def test_other_inputs_take_the_reference_form():
    """A one-bin request and an integer matrix go through the reference code, a one-dimensional column becomes one matrix column."""
    X = cp.asarray(np.arange(12, dtype=np.int64).reshape(6, 2))
    assert bool(cp.array_equal(rb.rank_bin_codes_batch_gpu_resident(X, 3), rb.rank_bin_codes_batch_gpu_resident_reference(X, 3)))
    col = cp.asarray(np.random.default_rng(1).standard_normal(50))
    assert rb.rank_bin_codes_batch_gpu_resident(col, 1).shape == (50, 1)


@pytest.mark.parametrize("first", [1, 3, 5])
def test_column_blocks_give_the_codes_of_one_block_and_retry_narrower_on_out_of_memory(monkeypatch, first):
    """The fused codes computed in column blocks (any first width, the first block running out of device memory and retried at half the width) are the one-block codes, and no fallback runs."""
    from mlframe.feature_selection.filters import _device_blocks as blocks
    from mlframe.feature_selection.filters import _device_sort_safe as dss

    rng = np.random.default_rng(3)
    X = rng.standard_normal((701, 7)).astype(np.float32)
    X[:, 1] = np.round(X[:, 1] * 3) / 3
    X[rng.random(701) < 0.1, 3] = np.nan
    Xd = cp.asarray(X)
    whole = rb.rank_bin_codes_batch_gpu_resident(Xd, 12)
    monkeypatch.setattr(blocks, "first_block", lambda cp_, n, k, itemsize, multiple: first)
    real_argsort = dss.device_argsort
    widths: list = []

    def tight_argsort(a, axis=-1, **kw):
        """Run out of memory on the first sort wider than one column, as a stage slot's limit does."""
        widths.append(int(a.shape[1]))
        if len(widths) == 1 and int(a.shape[1]) > 1:
            raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0)
        return real_argsort(a, axis=axis, **kw)

    monkeypatch.setattr(rb, "device_argsort", tight_argsort)
    monkeypatch.setattr(rb, "rank_bin_codes_batch_gpu_resident_reference", lambda *a, **k: pytest.fail("the fallback ran"))
    got = rb.rank_bin_codes_batch_gpu_resident(Xd, 12)
    assert bool(cp.array_equal(got, whole))
    completed = widths[1:] if first > 1 else widths  # a first width of 1 never runs out of memory, so every sort completes
    assert sum(completed) == 7 and max(widths) <= first
