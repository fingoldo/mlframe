"""24-F50: the incremental-basis walk makes the same keep/drop decisions as refitting ``linear_r2`` per candidate."""

import numpy as np

from mlframe.feature_selection import _linear_masking as lm


def _reference(X, accepted, importance, max_r2=lm.DEFAULT_MASKING_R2):
    """The per-candidate refit the incremental walk replaced."""
    out = np.asarray(accepted, dtype=bool).copy()
    imp = np.nan_to_num(np.asarray(importance, dtype=float), nan=-np.inf)
    kept = []
    for j in sorted(np.nonzero(out)[0].tolist(), key=lambda j: (-float(imp[j]), j)):
        if kept and lm.linear_r2(X[:, kept], X[:, j]) >= max_r2:
            out[j] = False
        else:
            kept.append(j)
    return out


def test_matches_refit_on_collinear_blocks():
    """Exact identities, near-duplicates, a constant and noise columns all get the reference decision."""
    rng = np.random.default_rng(0)
    for seed in range(15):
        rng = np.random.default_rng(seed)
        n, p = 200, 12
        X = rng.normal(size=(n, p))
        X[:, 3] = 2 * X[:, 0] - X[:, 1]
        X[:, 5] = X[:, 2] + 1e-3 * rng.normal(size=n)
        X[:, 7] = 4.0
        X[:, 9] = X[:, 0] + X[:, 4] + 0.5 * rng.normal(size=n)
        accepted = rng.random(p) < 0.85
        imp = rng.random(p)
        got = lm.drop_linearly_masked(X, accepted, imp)
        assert np.array_equal(got, _reference(X, accepted, imp)), seed


def test_non_finite_values_use_the_per_candidate_fit():
    """A NaN in an accepted column keeps the row-wise path, which is unchanged."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(100, 5))
    X[:, 2] = X[:, 0] + X[:, 1]
    X[5, 4] = np.nan
    acc = np.ones(5, dtype=bool)
    imp = np.arange(5, 0, -1, dtype=float)
    assert np.array_equal(lm.drop_linearly_masked(X, acc, imp), _reference(X, acc, imp))
