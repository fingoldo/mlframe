"""The strided content signature of a frame of several blocks reads each numpy block's sampled rows at once and gives the per-column path's signature; the inf check lists the float
columns of the frame itself."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import mlframe.feature_selection.filters._mrmr_fingerprints as F
from mlframe.feature_selection.filters._mrmr_validate_transform import _float_column_arrays


def _frames() -> dict:
    """Frames of several blocks: a row-major float block with columns added, pandas' own blocks of mixed dtypes with an object and a categorical column, and repeated names."""
    rng = np.random.default_rng(5)
    wide = pd.DataFrame(rng.standard_normal((3000, 40)).astype(np.float32), columns=[f"w{j}" for j in range(40)], copy=False)
    wide["i"] = rng.integers(0, 9, 3000)
    wide["d"] = rng.standard_normal(3000)
    wide["b"] = rng.integers(0, 2, 3000).astype(bool)
    mixed = pd.DataFrame({f"m{j}": rng.standard_normal(1500) for j in range(12)})
    mixed["o"] = np.array(["x", "y", "z"] * 500, dtype=object)
    mixed["c"] = pd.Categorical(rng.integers(0, 4, 1500))
    mixed["n"] = pd.array(rng.standard_normal(1500), dtype="Float64")
    for j in range(6):
        mixed[f"k{j}"] = rng.integers(0, 100, 1500).astype(np.int32)
    dup = pd.DataFrame(rng.standard_normal((800, 6)), columns=["a", "b", "a", "c", "d", "e"])
    return {"wide": wide, "mixed": mixed, "dup": dup}


@pytest.mark.parametrize("name", list(_frames()))
def test_block_samples_give_the_per_column_signature(monkeypatch, name):
    """The signature with the block samples equals the signature read column by column, and for unique names the block samples were used."""
    X = _frames()[name]
    assert F._single_block_matrix(X) is None, "the frame must take the column path"
    used = []
    real = F._block_row_samples

    def _spy(frame, rows):
        """Record the block samples handed back."""
        got = real(frame, rows)
        used.append(len(got))
        return got

    monkeypatch.setattr(F, "_block_row_samples", _spy)
    fast = F._content_array_signature(X)
    monkeypatch.setattr(F, "_block_row_samples", lambda frame, rows: {})
    slow = F._content_array_signature(X)
    if name == "dup":  # repeated names: no block samples, and the column path declines (a never-matching key) as before
        assert used == [] and fast[0] == slow[0] == "uncached"
        return
    assert fast == slow
    assert len(used) == 1 and used[0] >= 12


def test_a_changed_sampled_cell_changes_the_signature():
    """A changed cell on a sampled row changes the signature of a frame of several blocks."""
    X = _frames()["wide"]
    before = F._content_array_signature(X)
    Y = X.copy()
    Y.iloc[0, 3] = np.float32(Y.iloc[0, 3] + 1.0)
    assert F._content_array_signature(Y) != before


@pytest.mark.parametrize("name", list(_frames()))
def test_the_inf_check_lists_the_float_columns_of_the_frame_itself(name):
    """The float columns, nullable floats included, in frame order, as ``select_dtypes`` lists them; with unique names the arrays are the frame's own columns."""
    X = _frames()[name]
    got = _float_column_arrays(X)
    want = list(X.select_dtypes(include=["floating"]).columns)
    assert [c for c, _a in got] == want
    if X.columns.is_unique:
        for c, a in got:
            np.testing.assert_array_equal(np.asarray(a, dtype=float), X[c].to_numpy(dtype=float, na_value=np.nan))
            if isinstance(X[c].dtype, np.dtype):
                assert np.shares_memory(a, X[c].to_numpy())
