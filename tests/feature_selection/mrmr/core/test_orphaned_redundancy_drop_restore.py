"""A raw the redundancy sweep dropped for engineered children comes back when every one of those children has left the selection."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters._mrmr_fit_impl._pruned_raw_restore import orphaned_redundancy_drops, restore_pruned_raws
from mlframe.feature_selection.filters._residual_rescue_fe import MIN_ROWS


def _owner(y, engineered=()):
    """A stand-in estimator: rel_0 dropped for two compounds, rel_2 for one child that stays."""
    return SimpleNamespace(
        _raw_redundancy_dropped_={"rel_0", "rel_2"},
        _raw_redundancy_subsumers_={"rel_0": ["prod", "diff"], "rel_2": ["kept_child"]},
        _residual_rescue_pruned_raw_=[],
        _redundancy_emptied_raw_=True,
        _engineered_features_=list(engineered),
        _engineered_recipes_=[],
        _fe_prewarp_y_continuous_=y,
        fe_residual_rescue_enable=False,
        redundancy_policy="drop",
        fe_residual_rescue_operand_min_linear_gain=0.001,
    )


def test_only_raws_whose_subsumers_are_all_gone_are_orphaned():
    """A raw is orphaned only when none of its recorded subsumers is still selected."""
    owner = _owner(None)
    assert orphaned_redundancy_drops(owner, {"kept_child"}) == ["rel_0"]
    assert orphaned_redundancy_drops(owner, {"kept_child", "diff"}) == []


def test_thin_sample_restores_the_orphaned_raw():
    """Regression: rel_0 was dropped as subsumed by two compounds that the residual rescue then pruned, and an 800-row fit ended on random-feature columns of rel_0,
    rel_1 and the noise; the verdict rested on children no longer selected. Below the held-out row floor the orphan comes back; a raw whose child stays does not."""
    n = MIN_ROWS - 160
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"rel_0": rng.standard_normal(n), "rel_1": rng.standard_normal(n), "rel_2": rng.standard_normal(n)})
    y = (X["rel_0"] + X["rel_1"] + 0.3 * rng.standard_normal(n)).to_numpy()
    owner = _owner(y, engineered=["kept_child"])
    selected = [1]
    assert restore_pruned_raws(owner, X, selected, list(X.columns), {}, verbose=0)
    assert selected == [1, 0]
    assert owner._raw_redundancy_dropped_ == {"rel_2"}
    assert owner._redundancy_emptied_raw_ is False


def test_refit_starts_without_the_previous_fit_raw_drop_verdicts():
    """Regression: the raw-drop verdicts lived on the estimator across fits, so a refit on other data kept the old dropped names out of its rescue pools."""
    from mlframe.feature_selection.filters.mrmr import MRMR

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((300, 3)), columns=list("abc"))
    y = X["a"] + 0.1 * rng.standard_normal(300)
    m = MRMR(fe_max_steps=0, verbose=0)
    m._raw_redundancy_dropped_, m._residual_rescue_pruned_raw_, m._raw_redundancy_subsumers_ = {"zzz"}, ["zzz"], {"zzz": ["q"]}
    m.fit(X, y)
    assert "zzz" not in m._raw_redundancy_dropped_
    assert "zzz" not in m._residual_rescue_pruned_raw_
    assert "zzz" not in m._raw_redundancy_subsumers_
