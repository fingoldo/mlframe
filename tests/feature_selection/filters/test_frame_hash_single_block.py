"""The frame fingerprints read a single-dtype pandas frame through one 2-D view and give the digests of the per-column reads."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import mlframe.feature_selection.filters._mrmr_fingerprints as F


def _frames() -> dict:
    """Single-dtype frames in the layouts pandas produces: C and F order, integer, boolean, short, built from a dict."""
    rng = np.random.default_rng(1)
    frames = {
        "f32_c": pd.DataFrame(rng.standard_normal((5000, 40), dtype=np.float32)),
        "f64_f": pd.DataFrame(np.asfortranarray(rng.standard_normal((3000, 30)))),
        "i64": pd.DataFrame(rng.integers(0, 9, (2000, 20))),
        "bool": pd.DataFrame(rng.integers(0, 2, (1500, 18)).astype(bool)),
        "short": pd.DataFrame(rng.standard_normal((100, 17), dtype=np.float32)),
        "dict": pd.DataFrame({f"c{i}": rng.standard_normal(4000).astype(np.float32) for i in range(25)}),
    }
    for X in frames.values():
        X.columns = [f"c{i}" for i in range(X.shape[1])]
    return frames


@pytest.mark.parametrize("name", list(_frames()))
def test_single_block_digests_equal_the_per_column_digests(monkeypatch, name):
    """The view path runs for the frame and its strided signature and full hash equal those of the column-by-column path."""
    X = _frames()[name]
    assert F._single_block_matrix(X) is not None, "the frame must take the view path"
    fast = (F._content_array_signature(X), F._full_x_content_hash(X, fresh=True))
    monkeypatch.setattr(F, "_single_block_matrix", lambda frame: None)
    slow = (F._content_array_signature(X), F._full_x_content_hash(X, fresh=True))
    assert fast == slow


def test_a_changed_cell_changes_the_full_hash():
    """One changed value changes the full-content hash of the view path."""
    X = _frames()["f32_c"]
    before = F._full_x_content_hash(X, fresh=True)
    Y = X.copy()
    Y.iloc[1234, 7] += 1.0
    assert F._full_x_content_hash(Y, fresh=True) != before


def test_mixed_dtypes_duplicates_and_categoricals_keep_the_column_path():
    """A frame of two dtypes, one with repeated column names and one with a categorical column read column by column."""
    rng = np.random.default_rng(2)
    mixed = pd.DataFrame({"a": rng.standard_normal(50), "b": rng.integers(0, 3, 50)})
    dup = pd.DataFrame(rng.standard_normal((50, 3)), columns=["a", "a", "b"])
    cat = pd.DataFrame({"a": pd.Categorical(["x", "y"] * 25), "b": pd.Categorical(["u", "v"] * 25)})
    assert all(F._single_block_matrix(X) is None for X in (mixed, dup, cat))


def test_a_frame_of_one_dtype_in_several_blocks_is_not_copied(monkeypatch):
    """Columns of one dtype spread over several blocks (a column assigned after construction) are read column by column: no whole-frame matrix is built."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.standard_normal((200, 4)), columns=list("abcd"))
    X["e"] = rng.standard_normal(200)
    calls: list = []
    real = pd.DataFrame.to_numpy
    monkeypatch.setattr(pd.DataFrame, "to_numpy", lambda self, *a, **kw: calls.append(1) or real(self, *a, **kw))
    assert F._single_block_matrix(X) is None
    assert not calls
