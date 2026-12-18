"""The SHAP member of HybridSelector runs without a subset-size floor: it is not made to keep eight columns when eight survive the prescreen."""

from __future__ import annotations

import numpy as np
import pandas as pd

import mlframe.feature_selection.shap_proxied_fs as spf
from mlframe.feature_selection.hybrid_selector import HybridSelector


def test_shap_member_is_built_with_the_selector_default_floor(monkeypatch):
    """``_run_shap`` passes no ``min_features``, so ShapProxiedFS keeps its own floor of one column, and the member returns what the selector picked."""
    seen: dict = {}

    class _Stub:
        """Records the construction keywords; selects the first relevant column."""

        def __init__(self, **kw):
            seen.update(kw)

        def fit(self, X, y):
            """Select the first column of the frame it is given."""
            self.selected_features_ = [X.columns[0]]
            return self

    monkeypatch.setattr(spf, "ShapProxiedFS", _Stub)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((200, 10)), columns=[f"c{i}" for i in range(10)])
    y = (rng.random(200) < 0.5).astype(int)
    relevant = [f"c{i}" for i in range(8)]
    got = HybridSelector(use_fe=False, use_tree_member=False, random_state=0)._run_shap(X, y, relevant, None)
    assert "min_features" not in seen
    assert seen["prefilter_top"] == 8 and seen["random_state"] == 0
    assert got == ["c0"]
