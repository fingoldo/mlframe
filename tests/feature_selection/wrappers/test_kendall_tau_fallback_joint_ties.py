"""The njit Kendall fallback returns the same tau-b as scipy when pairs are tied in both variables."""

import numpy as np
import pytest

from mlframe.feature_selection.wrappers._univariate_ht import _kendall_tau_z


def test_tau_b_matches_scipy_with_joint_ties():
    """Duplicated (x, y) rows create joint ties; tau must equal scipy's tau-b."""
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    x = rng.integers(0, 4, 60).astype(np.float64)
    y = (x + rng.integers(0, 3, 60)).astype(np.float64)
    tau, _ = _kendall_tau_z(x, y)
    ref = stats.kendalltau(x, y, variant="b").statistic
    assert tau == pytest.approx(ref, abs=1e-9)
