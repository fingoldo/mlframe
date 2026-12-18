"""The dominant-candidate screen takes its sample from a supplied decision subsample and still finds a dominant column (and none when there is none)."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_dominant_candidate as D


def _frame(n=300_000, k=12, seed=0, dominant=True):
    """float32 noise columns, one of which (when ``dominant``) carries the binary target almost completely."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = pd.DataFrame(rng.standard_normal((n, k)).astype(np.float32), columns=[f"c{j}" for j in range(k)])
    if dominant:
        X["c3"] = (y * 4.0 + rng.standard_normal(n) * 0.2).astype(np.float32)
    return X, y


def test_supplied_sample_finds_the_dominant_column():
    """With a 40000-row random sample index the screen keeps the dominant column and the full-length scoring names it."""
    X, y = _frame()
    idx = np.sort(np.random.default_rng(1).choice(len(y), 40_000, replace=False))
    assert D.dominant_candidate(X, y, sample_idx=idx) == "c3"
    assert D.dominant_candidate(X, y) == "c3"


def test_supplied_sample_finds_nothing_in_noise():
    """No dominant column in pure noise, with or without the supplied sample."""
    X, y = _frame(dominant=False, seed=2)
    idx = np.sort(np.random.default_rng(3).choice(len(y), 40_000, replace=False))
    assert D.dominant_candidate(X, y, sample_idx=idx) is None and D.dominant_candidate(X, y) is None


def test_too_small_a_sample_falls_back_to_the_evenly_spaced_rows():
    """A sample below the minimum is not used: the screen still names the dominant column."""
    X, y = _frame(seed=4)
    assert D.dominant_candidate(X, y, sample_idx=np.arange(1000)) == "c3"


def test_sample_rows_are_scored_as_on_a_row_subsampled_frame():
    """``_column_mis`` at sample rows gathers them from the frame's columns; the MIs equal those of the row-subsampled frame it used to build (a frame from a C-ordered matrix, an int8 column, a
    column with a NaN)."""
    from mlframe.feature_selection.filters._fe_frame_ops import fe_stack_columns, fe_subsample_to_pandas
    from mlframe.feature_selection.filters._hermite_fe_mi import plugin_mi_classif_batch_dispatch

    X, y = _frame(n=60_000, k=10, seed=6)
    X["i8"] = np.random.default_rng(7).integers(0, 5, len(X)).astype(np.int8)
    X.loc[5, "c7"] = np.nan
    names = list(X.columns)
    rows = np.sort(np.random.default_rng(8).choice(len(y), 25_000, replace=False))
    codes = np.asarray(y)[rows].astype(np.int64)
    sub = fe_subsample_to_pandas(X[names], rows)
    mat = fe_stack_columns([np.asarray(sub[c]) for c in names], np.float32)
    mat = np.where(np.isfinite(mat), mat, np.float32(0.0))
    want = np.asarray(plugin_mi_classif_batch_dispatch(mat, codes, D._N_BINS), dtype=np.float64)
    np.testing.assert_array_equal(D._column_mis(X, names, codes, rows), want)


def test_shorter_frame_is_screened_on_a_quarter_of_its_rows(monkeypatch):
    """At 100000 rows (below the long-frame length) the screen scores a quarter of the rows evenly spaced, drops every noise column before the full-length scoring, and still names the dominant one."""
    X, y = _frame(n=100_000, seed=10)
    scored = []
    real = D._column_mis
    monkeypatch.setattr(D, "_column_mis", lambda X_, names, codes, rows=None: scored.append((len(codes), len(names))) or real(X_, names, codes, rows))
    assert D.dominant_candidate(X, y) == "c3"
    assert scored[0] == (25_000, 12) and scored[1] == (100_000, 1)
    scored.clear()
    Xn, yn = _frame(n=100_000, seed=11, dominant=False)
    assert D.dominant_candidate(Xn, yn) is None
    assert scored == [(25_000, 12)]


def test_shorter_frame_uses_a_decision_subsample_of_at_most_half_its_rows(monkeypatch):
    """Below the long-frame length a supplied subsample is the sample only when it is at most half the rows; a larger one gives way to the evenly spaced quarter."""
    X, y = _frame(n=100_000, seed=12)
    scored = []
    real = D._column_mis
    monkeypatch.setattr(D, "_column_mis", lambda X_, names, codes, rows=None: scored.append(len(codes)) or real(X_, names, codes, rows))
    idx = np.sort(np.random.default_rng(13).choice(len(y), 40_000, replace=False))
    assert D.dominant_candidate(X, y, sample_idx=idx) == "c3" and scored[0] == 40_000
    scored.clear()
    big = np.sort(np.random.default_rng(14).choice(len(y), 70_000, replace=False))
    assert D.dominant_candidate(X, y, sample_idx=big) == "c3" and scored[0] == 25_000


def test_very_short_frame_is_not_screened(monkeypatch):
    """Below four times the smallest usable sample the screen keeps every column (the sample would be the frame)."""
    X, y = _frame(n=60_000, seed=15)
    assert D._screened(X, list(X.columns), D._target_codes(np.asarray(y))) == list(X.columns)
