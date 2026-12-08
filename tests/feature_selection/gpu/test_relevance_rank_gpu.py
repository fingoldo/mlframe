"""The device relevance ranking scores equal the host ``_relevance_score`` and the njit twin."""

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")


def test_device_scores_match_host_score_and_njit_twin():
    """Continuous, tied, constant and negative-zero columns score as on the host."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_extra_basis_fe_generate import _relevance_score
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._relevance_rank_gpu import relevance_score_njit, relevance_scores

    rng = np.random.default_rng(2)
    n = 30000
    u = rng.standard_normal(n).astype(np.float32)
    cols = {"a": u, "b": rng.standard_normal(n).astype(np.float32), "tied": np.round(u * 2).astype(np.float32), "const": np.full(n, 2.0, dtype=np.float32)}
    z = u.copy()
    z[::7] = 0.0
    z[3::7] = -0.0
    cols["zeros"] = z
    X = pd.DataFrame(cols)
    rows = np.arange(n)
    y = (np.sin(u) + 0.1 * rng.standard_normal(n)).astype(np.float32)
    yy = y.astype(np.float64) - float(y.mean())
    got = relevance_scores([X[c].to_numpy() for c in X.columns], yy)
    assert got is not None
    for c, g in zip(X.columns, got):
        host = _relevance_score(X, c, rows, yy)
        assert g == pytest.approx(host, rel=1e-9, abs=1e-12), c
        assert relevance_score_njit(X[c].to_numpy(), yy) == pytest.approx(host, rel=1e-9, abs=1e-12), c
