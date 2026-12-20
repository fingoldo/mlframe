"""The collinearity pass streams (no Gram matrix) above its budgets and finds the pairs the Gram pass finds."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate as dg


def _frame(seed: int, n: int = 500, p: int = 80) -> pd.DataFrame:
    """Independent columns plus +-linear copies (scaled, shifted, sign-flipped), NaN-sprinkled columns and a near-collinear (not perfect) column."""
    rng = np.random.default_rng(seed)
    cols = {f"c{j}": rng.standard_normal(n) for j in range(p)}
    cols["scaled"] = 3.0 * cols["c0"] + 7.0
    cols["flipped"] = -2.0 * cols["c1"] + 0.5
    cols["flipped_copy_of_a_copy"] = -1.0 * cols["scaled"]
    nan_col = cols["c2"].copy()
    nan_col[rng.random(n) < 0.1] = np.nan
    cols["nan_base"] = nan_col
    cols["nan_scaled"] = nan_col * 5.0 - 1.0
    cols["near"] = cols["c3"] + 0.3 * rng.standard_normal(n)
    return pd.DataFrame(cols)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_streaming_pass_equals_the_gram_pass(seed):
    """Forcing the streaming branch (a column limit below the width) gives the same verdicts as the Gram branch, sign flips and NaN fills included."""
    X = _frame(seed)
    gram = dg.audit_degenerate_columns(X)
    streamed = dg.audit_degenerate_columns(X, max_collinearity_cols=3)
    assert streamed == gram
    assert gram["scaled"] == "collinear_with:c0" and gram["flipped"] == "collinear_with:c1"
    assert gram["flipped_copy_of_a_copy"] == "collinear_with:c0"  # the earliest reference, not the intermediate copy that is itself flagged
    assert gram["nan_scaled"] == "collinear_with:nan_base"
    assert "near" not in gram


def test_streaming_branch_is_logged_and_not_skipped(caplog):
    """Above the budget the pass says it streams, and the collinear verdicts are still reported (the byte budget goes the same way)."""
    X = _frame(0)
    with caplog.at_level(logging.INFO, logger="mlframe.feature_selection.filters._mrmr_degenerate"):
        by_cols = dg.audit_degenerate_columns(X, max_collinearity_cols=3)
        by_bytes = dg.audit_degenerate_columns(X, max_collinearity_bytes=1024)
    assert by_cols["scaled"] == by_bytes["scaled"] == "collinear_with:c0"
    assert sum("the collinearity pass streams" in r.getMessage() for r in caplog.records) == 2


_PEAK_SCRIPT = """
import orjson, tracemalloc
import numpy as np, pandas as pd
from mlframe.feature_selection.filters import _mrmr_degenerate as dg
rng = np.random.default_rng(5)
n, p = 5_000, 800
X = pd.DataFrame(rng.standard_normal((n, p)), columns=[f"c{j}" for j in range(p)])
X["copy"] = 2.0 * X["c7"] - 1.0
# warm-up on the full frame: a cold numba cache compiles the tiled transpose and the candidate kernel inside the traced call
# (0.67 frame copies cold, 0.13 warm); a 300-row frame reaches neither
dg.audit_degenerate_columns(X, max_collinearity_cols=3)
tracemalloc.start()
reasons = dg.audit_degenerate_columns(X, max_collinearity_cols=3)
_, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(orjson.dumps({"copy": reasons.get("copy"), "fraction": peak / (n * p * 8)}).decode())
"""


def test_streaming_holds_only_a_few_vectors():
    """The streamed pass allocates no (p, n) matrix: its traced peak stays far below the frame size.

    Measured in a fresh interpreter: ``tracemalloc`` counts the allocations of every thread of the process, and in a shared CI worker the pools an earlier test left
    running pushed the in-process reading from 0.13-0.17 to 0.43 of a frame (macOS shard 9) while the same file sequence alone reads 0.13-0.17."""
    import os
    import subprocess
    import sys

    import mlframe
    import orjson

    env = dict(os.environ)
    package_root = os.path.dirname(os.path.dirname(mlframe.__file__))  # the directory that holds the mlframe package this test imported
    env["PYTHONPATH"] = os.pathsep.join(p for p in (package_root, env.get("PYTHONPATH", "")) if p)
    done = subprocess.run([sys.executable, "-c", _PEAK_SCRIPT], capture_output=True, text=True, env=env, timeout=600, check=False)
    assert done.returncode == 0, done.stderr[-2000:]
    result = orjson.loads(done.stdout.strip().splitlines()[-1])
    assert result["copy"] == "collinear_with:c7"
    assert result["fraction"] < 0.35, f"streamed audit peak {result['fraction']:.2f} frame copies"
