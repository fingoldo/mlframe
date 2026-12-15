"""A cross-basis triplet is kept only when every leg adds information beyond the product of the other two."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._orthogonal_triplet_fe import hybrid_orth_mi_triplet_fe


def _frame(kind: str, seed: int = 0, n: int = 6000):
    """Three signal columns s0..s2 plus six noise columns; ``xor``: y = 1{s0 s1 s2 > 0} (zero marginal MI per leg), ``linear``: a linear threshold, ``nan``: linear
    with 30% missing values per column."""
    rng = np.random.default_rng(seed)
    s = rng.standard_normal((n, 3))
    X = pd.DataFrame({**{f"s{i}": s[:, i] for i in range(3)}, **{f"n{i}": rng.standard_normal(n) for i in range(6)}})
    if kind == "xor":
        y = (s[:, 0] * s[:, 1] * s[:, 2] > 0).astype(int)
    else:
        y = (2.0 * s[:, 0] - 1.3 * s[:, 1] + 0.8 * s[:, 2] + 0.3 * rng.standard_normal(n) > 0).astype(int)
    if kind == "nan":
        for c in X.columns:
            X.loc[rng.choice(n, int(0.3 * n), replace=False), c] = np.nan
    return X, y


@pytest.mark.parametrize("kind", ["xor", "linear", "nan"])
def test_a_noise_leg_does_not_ride_on_a_signal_pair_and_the_xor_triplet_stays(kind):
    """Regression: the triplet gate only asked for conditional MI given the strongest leg, so ``n1*s0*s1`` (a noise leg on the s0, s1 pair) passed on the pair's
    information and, under emit_both, put n1 into the raw output (NaN-heavy robustness fixtures). The 3-way XOR, whose legs have no marginal MI, must still pass."""
    X, y = _frame(kind)
    X_aug, _, scores = hybrid_orth_mi_triplet_fe(X, y)
    kept = [c for c in X_aug.columns if "*" in str(c)]
    assert kept and all(str(c).split("__")[0] == "s0*s1*s2" for c in kept), (kept, scores[["engineered_col", "cmi_gain", "leg_gain"]].head(6))
