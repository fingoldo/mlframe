"""The column blocks of the honest null run two at a time: the results, in order, are the sequential ones, and two blocks are really in flight."""

import threading
import time

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _honest_mdlp_null as hn


def test_two_blocks_in_flight_results_in_order():
    """The helper keeps the order of the blocks and has two of them running at once."""
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def run_block(start: int) -> int:
        """Record how many blocks run at once, wait a little, and return the start squared."""
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        with lock:
            state["now"] -= 1
        return start * start

    starts = list(range(0, 40, 5))
    assert hn._column_blocks_pipelined(run_block, starts) == [s * s for s in starts]
    assert state["peak"] == 2


def test_pipelined_null_equals_sequential(monkeypatch):
    """Column blocks under the permutation blocks: the pipelined null equals the null with the pipeline switched off, value for value."""
    from mlframe.feature_selection.filters._honest_spec import build_honest_spec

    rng = np.random.default_rng(3)
    n = 900
    X = pd.DataFrame(rng.standard_normal((n, 6)).astype(np.float32), columns=list("abcdef"))
    y = (X["a"].to_numpy() + 0.5 * X["b"].to_numpy() + 0.7 * rng.standard_normal(n) > 0).astype(np.int8)
    codes = np.zeros((n, 7), dtype=np.int8)
    codes[:, 6] = y
    nbins = np.full(7, 8, dtype=np.int64)
    monkeypatch.setattr(hn, "_NULL_COLUMNS_BLOCK_BYTES", 1)  # one column a block: six blocks
    calls = []
    real = hn._column_blocks_pipelined
    monkeypatch.setattr(hn, "_column_blocks_pipelined", lambda f, s: (calls.append(len(s)), real(f, s))[1])
    piped = hn._njit_null_columns(build_honest_spec(X, list(X.columns), y, 6), codes, nbins, 6, [0, 1, 2, 3, 4, 5], 29, 5)
    monkeypatch.setenv("MLFRAME_HONEST_BLOCK_PIPELINE", "0")
    plain = hn._njit_null_columns(build_honest_spec(X, list(X.columns), y, 6), codes, nbins, 6, [0, 1, 2, 3, 4, 5], 29, 5)
    assert calls and calls[0] == 6
    assert np.array_equal(piped[0], plain[0]) and np.array_equal(piped[1], plain[1])
