"""Regression test for audit 11-F10: the CMIM arm extends each candidate's running minimum instead of recomputing it, with an identical order."""

import numpy as np
import pandas as pd

from mlframe.feature_selection._benchmarks.fs_hybrid._arms_it_family import InformationGreedyArm


def test_incremental_cmim_gives_the_same_order_and_far_fewer_kernel_calls(monkeypatch):
    """Compare against the recompute-from-scratch behaviour (cache wiped before every score) on a small frame."""
    from mlframe.feature_selection.filters import _jmim_scorer

    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame(rng.normal(size=(n, 12)), columns=[f"f{i}" for i in range(12)])
    y = ((X["f0"] + X["f1"] * X["f2"] + 0.3 * rng.normal(size=n)) > 0).astype(int).to_numpy()

    calls = {"n": 0}
    real = _jmim_scorer._joint_mi_3d_njit

    def counting(*args):
        """Count kernel calls and delegate."""
        calls["n"] += 1
        return real(*args)

    monkeypatch.setattr(_jmim_scorer, "_joint_mi_3d_njit", counting)
    arm = InformationGreedyArm("cmim", k=5, max_order=8)
    incremental = arm._compute(X, y)["ranked_prefix"]
    fast_calls = calls["n"]

    original_score = InformationGreedyArm._score

    def wiping(self, *args, **kwargs):
        """Forget the running minima before every score, as the old code did."""
        self._cmim_cache = {}
        return original_score(self, *args, **kwargs)

    monkeypatch.setattr(InformationGreedyArm, "_score", wiping)
    calls["n"] = 0
    reference = InformationGreedyArm("cmim", k=5, max_order=8)._compute(X, y)["ranked_prefix"]
    assert incremental == reference
    assert fast_calls < calls["n"]
