"""Below the rows a held-out linear gain needs, the final subsumption pass keeps the raw columns it would drop on information alone."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.filters._mrmr_fit_impl._final_subsumption_stage import _without_linearly_useful
from mlframe.feature_selection.filters._residual_rescue_fe import MIN_ROWS


def test_thin_sample_keeps_the_raw_columns_and_drops_the_engineered_ones():
    """Regression: a product and a difference of rel_0 and rel_1 determine both, so the information test dropped the raws; with fewer than MIN_ROWS rows the linear
    guard returned that verdict unchecked, and a 640-row fit on a linear target lost 0.25 of held-out R2 against the two raw columns."""
    n = MIN_ROWS - 160
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    candidates = {"rel_0": a, "rel_1": b, "rff_1": np.cos(a + b), "prod": a * b, "diff": b - a}
    y = a + 0.8 * b + 0.3 * rng.standard_normal(n)
    owner = SimpleNamespace(feature_names_in_=np.array(["rel_0", "rel_1"]), fe_residual_rescue_operand_min_linear_gain=0.001)
    still_dropped = _without_linearly_useful(owner, ["rel_0", "rel_1", "rff_1"], candidates, ["prod", "diff"], y)
    assert still_dropped == ["rff_1"]


def test_raw_dropped_for_children_this_pass_removes_comes_back():
    """Regression: an earlier sweep dropped rel_0 as subsumed by random-feature children; the final pass then dropped those children, and a 640-row fold
    lost 0.23 of held-out linear R2 (0.624 against 0.857 on the raw columns). The raw now returns when the engineered columns naming it are gone."""
    import pandas as pd

    from mlframe.feature_selection.filters._mrmr_fit_impl._final_subsumption_stage import _restored_raws

    n = MIN_ROWS - 160
    rng = np.random.default_rng(1)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    X = pd.DataFrame({"rel_0": a, "rel_1": b})
    raw_set = frozenset(X.columns)
    owner = SimpleNamespace(feature_names_in_=np.array(["rel_0", "rel_1"]), _raw_redundancy_dropped_={"rel_0"}, fe_residual_rescue_operand_min_linear_gain=0.001)
    candidates = {"rel_1": b, "mul(rel_0,rel_1)": a * b + 0.1 * np.cos(a), "prod": a * b, "diff": b - a}
    y = a + 0.8 * b + 0.3 * rng.standard_normal(n)
    restored = _restored_raws(owner, X, ["mul(rel_0,rel_1)"], candidates, ["prod", "diff"], ["rel_1"], raw_set, ["rel_1"], y)
    assert restored == ["rel_0"]
    # a raw whose subsuming children all stay is left out
    assert _restored_raws(owner, X, [], candidates, ["prod", "diff"], ["rel_1"], raw_set, ["rel_1"], y) == []
