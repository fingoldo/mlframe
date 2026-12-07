"""The KSG batch with missing values scores each incomplete column on its finite rows exactly as the whole-block gather did."""

from __future__ import annotations

import numpy as np

from mlframe.feature_selection.filters._orthogonal_ksg_mi_fe import _ksg_mi_batch, _ksg_mi_batch_with_missing


def test_matches_the_per_column_reference_on_a_frame_with_holes():
    """Columns with NaN in a third of their rows: the output equals ``_ksg_mi_batch`` of each column on its finite rows (the old ``X[rows][:, [j]]`` form), bit for bit."""
    rng = np.random.default_rng(0)
    n, p = 400, 8
    X = rng.standard_normal((n, p)).astype(np.float32)
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0).astype(np.int64)
    for j in (2, 5, 6):
        X[rng.random(n) < 0.33, j] = np.nan
    finite = np.isfinite(X)
    got = _ksg_mi_batch_with_missing(X, y, finite, n_neighbors=3, random_state=1)
    want = np.zeros(p)
    complete = finite.all(axis=0)
    want[complete] = _ksg_mi_batch(X[:, complete], y, n_neighbors=3, random_state=1)
    for j in np.flatnonzero(~complete):
        rows = finite[:, j]
        want[j] = _ksg_mi_batch(X[rows][:, [j]], y[rows], n_neighbors=3, random_state=1)[0]
    assert np.array_equal(got, want)
    assert (got[[2, 5, 6]] != 0.0).any()
