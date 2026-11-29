"""14-F7: the array and DataFrame branches share one |corr| helper and agree with each other."""

import numpy as np
import pandas as pd

from mlframe.feature_selection.wrappers import _auto_tune as at


def test_abs_target_corr_cases():
    """Test abs target corr cases."""
    rng = np.random.default_rng(0)
    y = rng.normal(size=200)
    assert at._abs_target_corr(-y, y) == np.float64(1.0) or abs(at._abs_target_corr(-y, y) - 1.0) < 1e-12
    assert at._abs_target_corr(np.ones(200), y) is None
    short = np.full(200, np.nan)
    short[:5] = y[:5]
    assert at._abs_target_corr(short, y) is None


def test_array_and_frame_branches_agree():
    """Test array and frame branches agree."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = X[:, 0] * 2 + rng.normal(size=300)
    X[::7, 1] = np.nan
    a = at._array_column_signals(X, y, 4)
    f = at._column_signals(pd.DataFrame(X), y, 4, 300)
    assert a[1] == f[3] and a[2] == f[4] and a[0] == f[5]
