"""FE auto-escalation subsamples only the operands of its eligible pairs, and decides the same as on the whole subsampled frame.

The decision reads its operands by name; subsampling the whole frame copied 30000 rows of every column (1.2 GB at 100000 x 10000, next to the fit's host-RAM peak).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _fe_auto_escalation as E
from mlframe.feature_selection.filters.mrmr import MRMR


def _case(n: int = 3000, wide: int = 60, seed: int = 0):
    """A frame with a planted a*b interaction among ``wide`` noise columns, its quantile codes and a fitted-looking selector."""
    from mlframe.feature_selection.filters.discretization import discretize_array

    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, wide)), columns=[f"x{i}" for i in range(wide)])
    y = np.sin(2.0 * X["x0"].to_numpy()) * X["x1"].to_numpy() + 0.1 * rng.normal(size=n)
    classes_y = discretize_array(arr=y, n_bins=10, method="quantile", dtype=np.int32)
    sel = MRMR(verbose=0, random_state=seed)
    sel.feature_names_in_ = list(X.columns)
    sel.fe_check_pairs_subsample_n = 1500
    rk = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(np.float64)
    sel._fe_escalation_y_rank_ = rk / (n - 1)
    return sel, X, classes_y


def _run(sel, X, classes_y):
    """One escalation over the pairs (0, 1) and (2, 3)."""
    return E.run_fe_auto_escalation(
        sel, failed_pairs=[((0, 1), 0.5), ((2, 3), 0.01)], X=X, cols=list(X.columns), classes_y=classes_y, pair_maxt_floor=0.0, admitted_pool={}, verbose=0
    )


def test_the_subsample_holds_only_the_operands(monkeypatch):
    """The frame handed to the subsample has the four operand columns, not the 60 of the frame."""
    seen = []
    real = E._subsample_decision_inputs

    def spy(self, X, *a, **k):
        """Record the columns of the frame to subsample."""
        seen.append(list(X.columns))
        return real(self, X, *a, **k)

    monkeypatch.setattr(E, "_subsample_decision_inputs", spy)
    sel, X, classes_y = _case()
    _run(sel, X, classes_y)
    assert len(seen) == 1 and sorted(seen[0]) == ["x0", "x1", "x2", "x3"]


def test_the_decision_equals_the_one_on_the_whole_frame(monkeypatch):
    """Admitted names and values are the same as when the whole frame is subsampled."""
    sel, X, classes_y = _case()
    narrow = _run(sel, X, classes_y)
    monkeypatch.setattr(E, "_operand_columns", lambda X, names: X)
    sel2, X2, classes_y2 = _case()
    whole = _run(sel2, X2, classes_y2)
    assert narrow and [c["name"] for c in narrow] == [c["name"] for c in whole]  # three candidates of (x0, x1) are admitted
    assert all(np.array_equal(np.asarray(a["values"]), np.asarray(b["values"])) for a, b in zip(narrow, whole))
    assert sel.fe_escalation_info_["proposed"] == sel2.fe_escalation_info_["proposed"]
