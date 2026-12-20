"""The pair search's row subsample is a rows view, not a full-width copy of the frame.

``check_prospective_fe_pairs`` used to take ``X.iloc[sample_idx]`` over every column of the frame; on a 10000-column frame with a 30000-row subsample that is a
1.1 GB copy per concurrent pair-search thread, for the few dozen operand and external-factor columns the search reads. It now keeps the full frame and the row
index, and each reader gathers the rows of the one column it needs. The result must equal the copy's, and the copy must not be made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_core, _pairs_core_helpers, _pairs_core_parts
from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_core_helpers import _RowSubsample, frame_and_rows
from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_core_steps import _check_prospective_fe_step1_def_extval_raw, _engineered_operand_vals

from ..test_pair_scoring_concurrency import _assert_same, _emitted, _inputs


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """CPU kernels only: the comparison must not depend on a device."""
    monkeypatch.setenv("MLFRAME_DISABLE_GPU", "1")


def _subsampled_inputs(seed: int) -> dict:
    """The concurrency test's pair search over 3000 rows with a 1200-row subsample."""
    kw = _inputs(seed, n=3000)
    kw["subsample_n"] = 1200
    return kw


def _copying_subsample(*args):
    """The former subsample: a full-width row copy of the frame."""
    X, idx, *rest = _pairs_core_helpers._check_prospective__use_subsample(*args)
    if isinstance(X, _RowSubsample):
        X = X.frame.iloc[X.idx].reset_index(drop=True)
    return (X, idx, *rest)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_the_rows_view_returns_what_the_full_copy_returned(monkeypatch, seed):
    """Same result dict and the same emitted columns as the search over a full-width row copy."""
    viewed = _pairs_core.check_prospective_fe_pairs(**_subsampled_inputs(seed))
    assert _emitted(viewed), "no pair was admitted; the comparison lost its subject"
    monkeypatch.setattr(_pairs_core_parts, "_check_prospective__use_subsample", _copying_subsample)
    copied = _pairs_core.check_prospective_fe_pairs(**_subsampled_inputs(seed))
    _assert_same(copied, viewed)


def test_the_subsample_makes_no_row_copy_of_the_frame(monkeypatch):
    """No ``iloc`` row gather over the whole frame: the subsample hands back a view of the caller's frame and its row index."""
    seen = []
    real = _pairs_core_helpers._check_prospective__use_subsample

    def spy(*args):
        """Record the frame the subsample hands to the search."""
        out = real(*args)
        seen.append(out[0])
        return out

    monkeypatch.setattr(_pairs_core_parts, "_check_prospective__use_subsample", spy)
    kw = _subsampled_inputs(0)
    frame = kw["X"]
    _pairs_core.check_prospective_fe_pairs(**kw)
    (X,) = seen
    assert isinstance(X, _RowSubsample) and X.frame is frame and len(X) == 1200


def _densify(a):
    """The pair search's nullable densify: an extension array to float64 with NaN for nulls, anything else as is."""
    return a.to_numpy(dtype=np.float64, na_value=np.nan) if isinstance(a, pd.api.extensions.ExtensionArray) else a


def _reader(X, n_full, idx, original_cols):
    """The memoised raw-column reader of one pair search over ``X``."""
    names = [*frame_and_rows(X)[0].columns]
    return _check_prospective_fe_step1_def_extval_raw({}, original_cols, X, _densify, True, names, None, True, n_full, idx)


def test_a_raw_column_read_through_the_view_equals_the_copy():
    """float32, nullable Int64 and float64 raw columns: the view's rows equal the copy's, nulls densified to NaN."""
    n = 50
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "a": rng.normal(size=n).astype(np.float32),
            "b": pd.array([None if i % 7 == 0 else i for i in range(n)], dtype="Int64"),
            "c": rng.normal(size=n),
        }
    )
    idx = rng.choice(n, size=20, replace=False)
    original_cols = {0: 0, 1: 1, 2: 2}
    copy = frame.iloc[idx].reset_index(drop=True)
    via_view = _reader(_RowSubsample(frame, idx), n, idx, original_cols)
    via_copy = _reader(copy, n, idx, original_cols)
    for var in original_cols:
        got, want = via_view(var), via_copy(var)
        assert got.dtype == want.dtype and np.array_equal(got, want, equal_nan=True)


def test_an_engineered_operand_read_by_name_through_the_view_equals_the_copy():
    """An engineered column (no raw position) is read by name; the view gathers its subsample rows."""
    n = 40
    rng = np.random.default_rng(5)
    frame = pd.DataFrame({"a": rng.normal(size=n), "eng": rng.normal(size=n).astype(np.float32)})
    idx = rng.choice(n, size=15, replace=False)
    got = _engineered_operand_vals("eng", _RowSubsample(frame, idx), None, True, idx, n, lambda a: a)
    want = frame.iloc[idx]["eng"].to_numpy()
    assert got.dtype == want.dtype and np.array_equal(got, want)


def test_a_polars_frame_is_read_through_the_view_too():
    """The polars path gathers the subsample rows of the one column as well."""
    pl = pytest.importorskip("polars")
    n = 30
    rng = np.random.default_rng(9)
    frame = pl.DataFrame({"a": rng.normal(size=n), "eng": rng.normal(size=n)})
    idx = rng.choice(n, size=12, replace=False)
    view = _RowSubsample(frame, idx)
    read = _check_prospective_fe_step1_def_extval_raw({}, {0: 0}, view, lambda a: a, True, ["a", "eng"], None, True, n, idx)
    assert np.array_equal(read(0), frame["a"].to_numpy()[idx])
    assert np.array_equal(read(1), frame["eng"].to_numpy()[idx])


def test_frame_and_rows_reads_a_plain_frame_whole():
    """A plain frame (no subsample) is read whole: no row index."""
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    assert frame_and_rows(frame) == (frame, None)
