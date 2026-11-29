"""Regression test for audit 34-F14: the streamed collinearity Gram uses feature-sized row blocks and decides pairs exactly as before."""

import numpy as np
import pandas as pd

from mlframe.training.composite.discovery import _lazy_dedup
from mlframe.training.composite.discovery._lazy_dedup import StreamedCollinearity, _row_block


def test_row_block_shrinks_the_gather_count_for_wide_frames():
    """The block grows as the frame gets wider-per-byte but never falls below the floor, so 500 columns need far fewer blocks than 8192 rows gave."""
    assert _row_block(500) > 8 * 8192 // 2
    assert _row_block(10**6) == 8192 and _row_block(1) >= _row_block(500)


def test_keep_mask_is_the_same_for_any_block_size(monkeypatch):
    """A near-duplicate column is dropped identically with a tiny block and the adaptive block."""
    rng = np.random.default_rng(0)
    n = 3000
    a, b = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({"a": a, "a2": a + 1e-3 * rng.normal(size=n), "b": b, "c": rng.normal(size=n)})
    rows = np.arange(n)
    masks = []
    for block in (7, 500, None):
        if block is not None:
            monkeypatch.setattr(_lazy_dedup, "_row_block", lambda f, block=block: block)
        masks.append(StreamedCollinearity(df, list(df.columns), rows, corr_threshold=0.95).keep_mask(np.array([], dtype=int)).tolist())
    assert masks[0] == masks[1] == masks[2] == [True, False, True, True]
