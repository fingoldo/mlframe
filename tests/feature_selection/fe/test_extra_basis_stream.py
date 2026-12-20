"""Extra-basis decision in blocks of source columns (``_orth_extra_basis_stream``): a frame whose legs would not fit the host memory at once is decided block by block,
and the scores, the recipes and the appended winners are those of the one-pass decision."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_extra_basis_stream as S
from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe_generate import hybrid_orth_extra_basis_fe_with_recipes


def _frame(n: int = 1500, p: int = 9, seed: int = 0) -> "tuple[pd.DataFrame, np.ndarray]":
    """Noise columns plus an oscillatory, a bent and a duplicated source; the classes follow the first two."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"f{i}": rng.standard_normal(n).astype(np.float32) for i in range(p)})
    X["f8"] = X["f3"]  # a collinear duplicate the dedup drops before the blocks are cut
    s = np.sin(2.6 * X["f0"].to_numpy()) + np.abs(X["f1"].to_numpy()) + 0.3 * rng.standard_normal(n)
    return X, (s > np.median(s)).astype(np.int64)


def _decide(X: pd.DataFrame, y: np.ndarray, max_adaptive_cols: "int | None") -> tuple:
    """The extra-basis decision with the adaptive and chirp detectors on."""
    return hybrid_orth_extra_basis_fe_with_recipes(X, y, top_k=4, fourier_adaptive=True, fourier_chirp=True, max_adaptive_cols=max_adaptive_cols)


@pytest.mark.parametrize("block_cols", [1, 3])
@pytest.mark.parametrize("max_adaptive_cols", [None, 2])
def test_blocks_equal_the_one_pass_decision(monkeypatch, block_cols, max_adaptive_cols):
    """The score table, the recipes and the appended columns of the blocked decision equal the one-pass ones (the relevance cap ranks over the whole list)."""
    X, y = _frame()
    monkeypatch.setattr(S, "BLOCK_COLS", None)
    monkeypatch.setattr(S, "host_share_bytes", lambda cap, share: 1 << 50)
    ref_X, ref_scores, ref_recipes = _decide(X, y, max_adaptive_cols)
    calls = []
    real = S.decide_in_column_blocks

    def spy(*a, **k):
        """Record the block size, then run the blocked decision."""
        calls.append(a[4])
        return real(*a, **k)

    monkeypatch.setattr(S, "decide_in_column_blocks", spy)
    monkeypatch.setattr(S, "BLOCK_COLS", block_cols)
    got_X, got_scores, got_recipes = _decide(X, y, max_adaptive_cols)
    assert calls == [block_cols]
    assert len(ref_scores) > 10
    pd.testing.assert_frame_equal(got_scores, ref_scores)
    assert [r.name for r in got_recipes] == [r.name for r in ref_recipes]
    assert list(got_X.columns) == list(ref_X.columns) and len(got_X.columns) > X.shape[1]
    pd.testing.assert_frame_equal(got_X, ref_X, rtol=1e-6, atol=1e-7)


def test_block_size_follows_the_free_memory(monkeypatch):
    """No blocks while the legs of every column fit half the free memory; past it, blocks of the columns a quarter of it (at most 2 GiB) holds."""
    monkeypatch.setattr(S, "BLOCK_COLS", None)
    per_col = 30_000 * S._BYTES_PER_LEG_ROW
    monkeypatch.setattr(S, "host_share_bytes", lambda cap, share: min(cap, int(share * 8 * 2**30)))
    assert S.stream_block_cols(30_000, 1000) is None  # 3.4 GB of legs against 4 GiB
    assert S.stream_block_cols(30_000, 10_000) == (2 << 30) // per_col  # 34 GB of legs: blocks of 639 columns


def test_block_raw_names_resolve_the_longest_source():
    """A block's raw set holds every raw name that extends a block name past ``"__"``, so a leg of ``city__NY`` is not stemmed to ``city``."""
    raw = ["city", "city__NY", "x", "x2__y", "z__w"]
    assert S._raw_names_for(["city", "x"], raw) == ["city", "x", "city__NY"]
    assert S._raw_names_for(["z"], raw) == ["z__w"]
