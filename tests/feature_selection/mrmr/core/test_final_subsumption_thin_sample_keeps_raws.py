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
