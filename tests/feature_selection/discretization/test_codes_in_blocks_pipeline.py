"""``categorize_dataset`` stacks the next block of a wide pandas frame on a worker thread while the current block is binned; the codes equal the serial block loop's."""

import threading

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters.discretization import _discretization_dataset as dd


def _frame(order: str, n: int = 4000, k: int = 75) -> pd.DataFrame:
    """A float32 frame over one ``order``-major array, NaN in two columns (one block takes the NaN fill path) and a few integer-valued columns."""
    rng = np.random.default_rng(5)
    A = rng.standard_normal((n, k)).astype(np.float32)
    A[::9, 4] = np.nan
    A[::13, 61] = np.nan
    A[:, 30] = rng.integers(0, 3, n)
    return pd.DataFrame(np.asarray(A, order=order), columns=[f"c{j}" for j in range(k)], copy=False)


@pytest.mark.parametrize("method", ["quantile", "uniform"])
@pytest.mark.parametrize("order", ["C", "F"])
def test_the_pipelined_blocks_give_the_serial_codes(monkeypatch, order, method):
    """Blocks of 16 columns (5 blocks, a short last one): every stack but none on the calling thread, the same codes, columns and bin counts as with ``stack_of`` dropped."""
    X = _frame(order)
    monkeypatch.setenv("MLFRAME_DISCRETIZE_COL_CACHE", "0")  # each call bins its own copy: a cache hit would hand the second call the first call's codes
    monkeypatch.setattr(dd, "_NUMERIC_BLOCK_BYTES", X.shape[0] * 4 * 16)
    orig_in_blocks = dd._codes_in_blocks
    threads = []

    def _spy(codes_of, cols, block_cols, stack_of=None):
        """Run the pipeline with a stack spy, recording which thread stacked each block."""
        assert stack_of is not None, "a pandas frame must take the pipelined loop"

        def _stack(b):
            """Record the thread, then stack."""
            threads.append(threading.current_thread() is threading.main_thread())
            return stack_of(b)

        return orig_in_blocks(codes_of, cols, block_cols, _stack)

    monkeypatch.setattr(dd, "_codes_in_blocks", _spy)
    got = dd.categorize_dataset(X, method=method, n_bins=6)
    monkeypatch.setattr(dd, "_codes_in_blocks", lambda codes_of, cols, block_cols, stack_of=None: orig_in_blocks(codes_of, cols, block_cols))
    want = dd.categorize_dataset(X, method=method, n_bins=6)
    assert len(threads) == 5 and not any(threads), threads
    np.testing.assert_array_equal(got[0], want[0])
    assert list(got[1]) == list(want[1])
    np.testing.assert_array_equal(got[2], want[2])
