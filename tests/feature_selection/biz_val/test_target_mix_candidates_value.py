"""PLAN-05: what ``fe_target_mix_candidates=True`` adds, recorded as a test.

A dominant linear term hides a weak x1*x2 interaction (1.8 percent of the variance). The candidate search is off by default because it has not been shown to pay: on this fixture the held-out ridge R2 and the
recovery of the weak term are the same with the search off and on, and the search costs wall time. The test fails when that changes (the search starts to help, or hurts), so the default is revisited then.
"""

import re

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from mlframe.feature_selection.filters.mrmr import MRMR

N, P, SHARE, NOISE = 6000, 10, 0.018, 0.6


def _make(seed: int):
    """y = 3*x0 + a weak x1*x2 term with the given variance share + Gaussian noise."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((N, P)), columns=[f"x{i}" for i in range(P)])
    dominant = 3.0 * X["x0"].to_numpy()
    weak_raw = X["x1"].to_numpy() * X["x2"].to_numpy()
    weak = weak_raw / weak_raw.std() * np.sqrt(SHARE / (1 - SHARE)) * dominant.std()
    return X, dominant + weak + NOISE * rng.standard_normal(N)


def _fit_and_score(X, y, candidates: bool, seed: int):
    """Held-out ridge R2 on the transform of a fit with the candidate search on or off, and whether a selected column is built from both x1 and x2."""
    tr = np.arange(len(y)) < int(len(y) * 0.7)
    m = MRMR(verbose=0, random_seed=seed, n_jobs=1, fe_max_steps=1, fe_target_mix_enable=True, fe_target_mix_candidates=candidates, fe_target_mix_max_bases=1)
    m.fit(X.iloc[tr], y[tr])
    xt, xe = (np.asarray(m.transform(X.iloc[mask]), dtype=float) for mask in (tr, ~tr))
    ok = np.isfinite(xt).all(0) & np.isfinite(xe).all(0)
    pred = Ridge(1.0).fit(xt[:, ok], y[tr]).predict(xe[:, ok])
    y_te = y[~tr]
    r2 = float(1 - np.sum((y_te - pred) ** 2) / np.sum((y_te - y_te.mean()) ** 2))
    weak = any({1, 2} <= {int(i) for i in re.findall(r"x(\d+)", str(nm))} for nm in m.get_feature_names_out())
    return r2, weak


@pytest.mark.parametrize("seed", [0, 1])
def test_the_candidate_search_adds_nothing_on_a_hidden_weak_term(seed):
    """Same held-out R2 (within 0.01) and the same weak-term recovery with the search off and on."""
    X, y = _make(seed)
    r2_off, weak_off = _fit_and_score(X, y, False, seed)
    r2_on, weak_on = _fit_and_score(X, y, True, seed)
    assert abs(r2_on - r2_off) < 0.01, f"the candidate search now changes the held-out R2: off {r2_off:.4f}, on {r2_on:.4f}; revisit the default"
    assert weak_on == weak_off, f"the candidate search now changes the weak-term recovery: off {weak_off}, on {weak_on}; revisit the default"
