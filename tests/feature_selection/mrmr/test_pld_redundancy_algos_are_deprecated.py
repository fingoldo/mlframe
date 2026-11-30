"""``pld_max`` and ``pld_mean`` have no implementation of their own: asking for one gives a FutureWarning (the value goes away), asking for ``fleuret`` gives none (AUD23-30)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters.mrmr import MRMR


def _frame():
    """A small frame with a real signal."""
    rng = np.random.default_rng(0)
    n = 600
    a, b = rng.normal(size=n), rng.normal(size=n)
    return pd.DataFrame({"a": a, "b": b, "n1": rng.normal(size=n)}), ((a + b) > 0).astype(np.int64)


@pytest.mark.parametrize("algo", ["pld_max", "pld_mean"])
def test_unimplemented_policy_warns_with_future_warning(algo):
    """The warning names the value and says it will be removed."""
    X, y = _frame()
    MRMR._FIT_CACHE.clear()
    with pytest.warns(FutureWarning, match=f"{algo}.*removed in a future release"):
        MRMR(random_state=0, verbose=0, fe_max_steps=0, full_npermutations=3, baseline_npermutations=2, mrmr_redundancy_algo=algo).fit(X, y)


def test_fleuret_gives_no_future_warning():
    """The implemented policy stays silent."""
    X, y = _frame()
    MRMR._FIT_CACHE.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MRMR(random_state=0, verbose=0, fe_max_steps=0, full_npermutations=3, baseline_npermutations=2, mrmr_redundancy_algo="fleuret").fit(X, y)
    assert [str(w.message) for w in caught if issubclass(w.category, FutureWarning) and "removed in a future release" in str(w.message)] == []
