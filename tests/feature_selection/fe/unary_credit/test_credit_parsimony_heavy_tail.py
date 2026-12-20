"""The credit parsimony judges removals on a bounded target: an exact signal column stays when the target has a tail far beyond the bound the columns are clipped at."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_credit_parsimony import eliminate


@pytest.mark.parametrize("seed", range(8))
def test_exact_signal_column_survives_among_junk_columns_on_a_heavy_tailed_target(seed):
    """``y = a ** 2 / b + log(c) * sin(d)`` with ``b`` uniform on (0, 1) has kurtosis in the thousands; the column that holds the signal (correlation 1.000) is kept and the three
    chance products of ``1 / b`` with other columns go, for every seed (before the target was bounded the exact column was dropped for seed 1 and junk was kept for others).
    """
    rng = np.random.default_rng(seed)
    n = 6000
    a, b, c, d = (rng.random(n) for _ in range(4))
    y = a**2 / b + np.log(c) * np.sin(d)
    columns = np.column_stack([a**2 / b + np.log(c) * np.abs(d), 1.0 / b, a / b, d / b])
    dropped = eliminate(columns, y, [0, 1, 2, 3], seed=seed)
    assert 0 not in dropped
    assert sorted(dropped) == [1, 2, 3]


def test_a_target_inside_the_bound_gives_the_same_decisions_as_before():
    """Nothing is clipped on a well-behaved target, and the losses are relative to the variance, so the elimination of an ordinary design is not changed by the bound."""
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.standard_normal((n, 3))
    y = 2.0 * x[:, 0] + 0.5 * rng.standard_normal(n)
    columns = np.column_stack([x[:, 0], x[:, 1], x[:, 2], x[:, 0] + 0.01 * rng.standard_normal(n)])
    dropped = eliminate(columns, y, [0, 1, 2, 3], seed=0)
    scaled = eliminate(columns, 1000.0 * y, [0, 1, 2, 3], seed=0)
    assert dropped == scaled
    assert 1 in dropped and 2 in dropped


def test_parsimony_edits_the_support_instead_of_replacing_it_with_the_list_it_was_handed():
    """The raw operands the passes before the parsimony re-attached are in ``support_`` only: with ``fe_drop_redundant_raw_operands=False`` they stay when the parsimony drops engineered columns."""
    import warnings

    import pandas as pd

    from mlframe.feature_selection.filters.mrmr import MRMR

    n = 2000
    rng = np.random.default_rng(42)
    a, b, e = (rng.uniform(0, 1, n) for _ in range(3))
    y = 0.30 * (a**2) / b + 0.01 * e
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fs = MRMR(verbose=0, random_state=42, redundancy_policy="drop", fe_drop_redundant_raw_operands=False)
        fs.fit(pd.DataFrame({"a": a, "b": b, "e": e}), pd.Series(y, name="y"))
    out = list(fs.get_feature_names_out())
    assert {"a", "b"} <= set(out), out
    assert "recip(b)" not in out and "mul(a,recip(b))" not in out, out
