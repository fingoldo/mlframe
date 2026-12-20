"""The fit reads its working frame through an object-dtype column index (arrow string labels are slow to walk and to look up): the caller's frame keeps its own index, the recorded
names are the same strings, and the selection is the one the arrow-indexed frame gives."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages import _inputs as I


def _frame(n: int = 2000, k: int = 12, seed: int = 0) -> "tuple[pd.DataFrame, np.ndarray]":
    """A float32 frame with string labels and a categorical column, and a target driven by two of its columns."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"x{j}" for j in range(k)])
    X["c"] = pd.Categorical(rng.integers(0, 4, n).astype(str))
    X.columns = pd.Index(list(X.columns), dtype=pd.StringDtype())  # string labels in a non-object index on every pandas version
    y = ((X["x0"] + 0.8 * X["x3"] + 0.3 * rng.standard_normal(n)) > 0).astype(np.int8).to_numpy()
    return X, y


def test_the_working_frame_gets_an_object_index_and_the_callers_keeps_its_own() -> None:
    """A shallow copy with object labels, the same strings, sharing the column buffers; the caller's frame is untouched."""
    X, _y = _frame()
    before = X.columns.dtype
    W = I._with_object_column_index(X)
    assert W is not X and W.columns.dtype == object and list(W.columns) == list(X.columns)
    assert X.columns.dtype == before
    assert np.shares_memory(W["x1"].to_numpy(), X["x1"].to_numpy())
    O = X.set_axis(pd.Index(list(X.columns), dtype=object), axis=1)
    WO = I._with_object_column_index(O)
    assert WO is not O and WO.columns.equals(O.columns) and WO.columns.dtype == object  # already object: the working copy keeps the labels and owns the column memo
    assert "_mlframe_column_arrays" not in O.__dict__ and "_mlframe_column_arrays" in WO.__dict__
    assert I._with_object_column_index(W) is W  # the working frame itself is not copied again


@pytest.mark.slow
def test_the_selection_and_names_match_the_arrow_indexed_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fit through the object-index working frame selects what the fit on the arrow-indexed frame selects, and records the caller's names."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _frame()
    calls = []
    orig = I._with_object_column_index

    def _spy(frame: pd.DataFrame) -> pd.DataFrame:
        """Record that the working frame was converted."""
        out = orig(frame)
        calls.append(out is not frame)
        return out

    monkeypatch.setattr(I, "_with_object_column_index", _spy)
    a = MRMR(verbose=0, random_seed=0, n_jobs=1).fit(X, y)
    assert calls and calls[0]
    monkeypatch.setattr(I, "_with_object_column_index", lambda frame: frame)
    MRMR._FIT_CACHE.clear()  # the same inputs and params would replay the first fit
    b = MRMR(verbose=0, random_seed=0, n_jobs=1).fit(X, y)
    assert list(a.get_feature_names_out()) == list(b.get_feature_names_out())
    assert list(a.feature_names_in_) == list(X.columns)
    np.testing.assert_array_equal(a.transform(X).to_numpy(), b.transform(X).to_numpy())


def test_the_signature_stage_already_reads_an_object_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fit signature (hashes and fingerprints, before ``_prepare_input_frame``) is computed on the object-index working frame, not on the caller's arrow-indexed one."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages import _fit_cache
    from mlframe.feature_selection.filters.mrmr import MRMR

    X, y = _frame(n=600, k=6)
    seen = []
    orig = _fit_cache._fit_signature

    def _spy(self, y_, X_, groups):
        """Record the label dtype the signature reads."""
        seen.append(X_.columns.dtype)
        return orig(self, y_, X_, groups)

    monkeypatch.setattr(_fit_cache, "_fit_signature", _spy)
    MRMR._FIT_CACHE.clear()
    MRMR(verbose=0, random_seed=0, n_jobs=1, fe_max_steps=0).fit(X, y)
    assert seen and seen[0] == np.dtype(object)
    assert X.columns.dtype != object  # the caller's frame keeps its index
