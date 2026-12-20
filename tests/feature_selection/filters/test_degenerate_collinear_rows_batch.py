"""The streaming collinearity pass confirms the candidates of a pandas frame (columns kept as one block) in one batched pass, not one unit column at a time."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _mrmr_degenerate as D
from mlframe.feature_selection.filters import _mrmr_degenerate_collinear as C


@pytest.mark.parametrize("copy", [False, True])
def test_pandas_candidates_confirmed_by_the_row_batch(copy, monkeypatch):
    """A sign-flipped affine copy and a scaled copy are found, and no candidate falls back to the per-column unit vectors."""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4000, 300)).astype(np.float32)
    a[:, 7] = -3.0 * a[:, 2] + 1.0
    a[:, 250] = 0.5 * a[:, 100]
    X = pd.DataFrame(a.copy() if copy else a)

    def _no_unit_column(*_a, **_k):
        """Fail if a candidate is confirmed one column at a time."""
        raise AssertionError("per-column confirmation used")

    monkeypatch.setattr(C, "_unit_column", _no_unit_column)
    out = D.audit_degenerate_columns(X, max_collinearity_cols=10)
    assert out == {7: "collinear_with:2", 250: "collinear_with:100"}


def test_row_batch_matches_the_unit_column_dot():
    """The batched correlation equals the dot product of the two unit columns, holes counted as the mean."""
    rng = np.random.default_rng(1)
    a = rng.standard_normal((5000, 6)).astype(np.float32)
    a[::37, 3] = np.nan
    # Fortran order makes each column one row of the frame's (K, n) block on every pandas version: pandas 2.x keeps a C-ordered array as a strided view
    # (the matrix path of _candidate_corrs_batch, not this one), pandas 3 copies it column-major.
    X = pd.DataFrame(np.asfortranarray(a))
    live = list(X.columns)
    pairs = [(0, 1), (1, 3), (2, 5)]
    got = C._candidate_corrs_rows(X, live, pairs)
    want = [float(C._unit_column(X, i) @ C._unit_column(X, j)) for i, j in pairs]
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
