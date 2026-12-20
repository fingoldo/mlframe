"""The row sample behind the blocked raw-MI floor's memo key equals the per-column strided slices, for columns of one matrix and for loose ones."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._unified_fe_gate import _row_sample_of_columns


def _reference(frame, cols, step, dtype):
    """The per-column strided slices, stacked."""
    return np.stack([np.asarray(frame[c].to_numpy(), dtype=dtype)[::step] for c in cols])


def test_sample_of_frame_built_from_one_matrix_matches_per_column_slices():
    """A frame built from a C-ordered float32 array: columns are views of one base, read as a row slice of it."""
    m = np.random.default_rng(2).standard_normal((5000, 30)).astype(np.float32)
    df = pd.DataFrame(m, columns=[f"c{j}" for j in range(30)])
    cols = [f"c{j}" for j in (3, 7, 8, 29, 0)]
    for dt in (np.float32, np.float64):
        got = _row_sample_of_columns(df, cols, 7, dt)
        np.testing.assert_array_equal(got, _reference(df, cols, 7, dt))
        assert got.dtype == np.dtype(dt)


def test_sample_of_loose_columns_matches_per_column_slices():
    """Columns of separate arrays take the fallback and give the same sample."""
    rng = np.random.default_rng(3)
    df = pd.DataFrame({f"c{j}": rng.standard_normal(3000) for j in range(5)})
    cols = list(df.columns)
    np.testing.assert_array_equal(_row_sample_of_columns(df, cols, 5, np.float32), _reference(df, cols, 5, np.float32))


def test_sample_hash_is_computed_once_per_frame_inside_a_fit_and_every_call_outside(monkeypatch):
    """Inside a fit the row-sample hash of one frame and column list is read once and reused (equal key); outside a fit, and after the fit-end release, it is read again."""
    from mlframe.feature_selection.filters import _unified_fe_gate as g
    from mlframe.feature_selection.filters._fit_scoped_release import release_fit_scoped_caches
    from mlframe.feature_selection.filters.mrmr import _mrmr_class_fit_helpers as helpers

    rng = np.random.default_rng(4)
    df = pd.DataFrame({f"c{j}": rng.standard_normal(4000) for j in range(6)})
    cols = list(df.columns)
    y = (rng.random(4000) > 0.5).astype(np.int8)
    reads = []
    real = g._row_sample_of_columns
    monkeypatch.setattr(g, "_row_sample_of_columns", lambda *a: reads.append(1) or real(*a))
    monkeypatch.setattr(g, "_BLOCKED_SAMPLE_HASH", {})  # this test's own hash table: no entry of an earlier test is seen or left behind

    g.clear_blocked_sample_hashes()
    outside = [g._blocked_floor_key(df, cols, y, 10, 3.5) for _ in range(2)]
    assert len(reads) == 2 and outside[0] == outside[1]

    monkeypatch.setattr(helpers, "_ACTIVE_FIT_COUNT", 1)
    reads.clear()
    inside = [g._blocked_floor_key(df, cols, y, 10, 3.5) for _ in range(3)]
    assert len(reads) == 1 and inside == [outside[0]] * 3
    assert g._blocked_floor_key(df, cols[:4], y, 10, 3.5) != outside[0] and len(reads) == 2  # another column list is its own entry

    release_fit_scoped_caches()
    reads.clear()
    assert g._blocked_floor_key(df, cols, y, 10, 3.5) == outside[0] and len(reads) == 1
    g.clear_blocked_sample_hashes()
