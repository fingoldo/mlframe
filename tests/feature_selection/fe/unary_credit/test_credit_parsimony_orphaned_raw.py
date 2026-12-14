"""The credit parsimony puts back a raw input whose every carrier it dropped, when the raw itself is worth the residual-rescue floor; a pure-noise input stays out."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._fe_credit_parsimony import eliminate, raws_orphaned_by_drop

FLOOR = 0.001


def _scene(seed: int = 0, n: int = 6000):
    """``y = a**2*b + w*dd``, with ``dd`` a small real term (about 0.2% of the variance) carried only by mixes ``a+dd``, ``a-dd`` and by the noise mix ``a+e``."""
    rng = np.random.default_rng(seed)
    a, b, dd, e = (rng.standard_normal(n) for _ in range(4))
    main = a**2 * b
    y = main + 0.045 * np.std(main) * dd
    X = pd.DataFrame({"a": a, "b": b, "dd": dd, "e": e})
    labels = [("eng", "mul(sq0(a),b)"), ("eng", "(a__add__dd)"), ("eng", "(a__sub__dd)"), ("eng", "(a__add__e)")]
    columns = [main, a + dd, a - dd, a + e]
    return X, y, labels, columns


def test_a_real_raw_whose_carriers_were_all_dropped_is_put_back():
    """The carriers of ``dd`` mix it with ``a`` and each costs less than ``R2_DROP``, so the elimination drops them all; ``dd`` itself beside the compound is above the floor and comes back.
    Before the fix the selection of ``y = a**2*b + 0.2*dd`` with outliers lost ``dd`` this way."""
    X, y, labels, columns = _scene()
    rows = np.arange(len(y))
    dropped = eliminate(np.column_stack(columns), y, [1, 2, 3], seed=0)
    assert {1, 2} <= set(dropped)
    assert raws_orphaned_by_drop(X, labels, dropped, columns, rows, y, FLOOR, seed=0) == ["dd"]


def test_a_noise_raw_whose_carrier_was_dropped_stays_out():
    """``e`` enters no term of the target: dropping its only carrier leaves it orphaned, but it is worth nothing beside the kept columns and is not put back."""
    X, y, labels, columns = _scene(seed=1)
    rows = np.arange(len(y))
    assert "e" not in raws_orphaned_by_drop(X, labels, [3], columns, rows, y, FLOOR, seed=1)


def test_a_raw_still_held_by_a_kept_column_is_not_put_back():
    """``dd`` is not orphaned while ``(a__sub__dd)`` stays in the output."""
    X, y, labels, columns = _scene(seed=2)
    rows = np.arange(len(y))
    assert raws_orphaned_by_drop(X, labels, [1], columns, rows, y, FLOOR, seed=2) == []
