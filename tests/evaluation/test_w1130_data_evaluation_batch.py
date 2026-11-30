"""Regression tests for the 2026-11-30 data-evaluation batch (02-F1, 02-F2, 03-F1, 03-F2, 03-F3)."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from mlframe.data.datasets._oracle import _exact_mi_independent
from mlframe.data.synthetic import generate_modelling_data
from mlframe.evaluation.constant_group_leak_scan import constant_group_target_scan
from mlframe.evaluation.distribution_matching_subset_search import _ks_statistic, _ks_statistic_njit
from mlframe.evaluation.leak_scan import _spearman_against


def test_02_f1_exact_mi_depends_on_column() -> None:
    """A noise column gets ~0 exact MI while the driver gets a clearly positive value."""
    rng = np.random.default_rng(0)
    x1 = rng.normal(size=4000)
    x2 = rng.normal(size=4000)
    p = 1.0 / (1.0 + np.exp(-3.0 * x1))
    driver = _exact_mi_independent(x1, p)
    noise = _exact_mi_independent(x2, p)
    assert driver is not None and noise is not None
    assert driver > 0.2
    assert noise < 0.05


def test_02_f2_repeated_columns_are_named() -> None:
    """n_repeated columns get names and both shuffle modes work."""
    for shuffle in (False, True):
        X, _y, fnames = generate_modelling_data(n_samples=200, n_repeated=2, random_state=0, shuffle=shuffle)
        assert len(fnames) == X.shape[1]
        assert sum(n.startswith("rep_") for n in fnames) == 2


def test_03_f1_rare_binary_noise_not_flagged() -> None:
    """A pure-noise grouping column against a 1 percent target is not flagged."""
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.01).astype(float)
    df = pd.DataFrame({"g": rng.integers(0, 50, 5000)})
    out = constant_group_target_scan(df, y, ["g"])
    assert not bool(out["flagged"].iloc[0])


def test_03_f2_ks_ties_match_scipy() -> None:
    """Tied values do not inflate the njit KS statistic."""
    a = np.array([1.0, 1, 2, 2, 3, 3])
    assert float(_ks_statistic_njit(a, a.copy())) < 1e-9
    rng = np.random.default_rng(1)
    u = rng.integers(0, 5, 300).astype(float)
    v = rng.integers(0, 5, 400).astype(float)
    assert abs(_ks_statistic(u, v) - ks_2samp(u, v).statistic) < 1e-9


def test_03_f3_nan_column_spearman_matches_dense() -> None:
    """A NaN column is still scored on its finite rows."""
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 3))
    y = x[:, 1] + rng.normal(size=200)
    x[::7, 1] = np.nan
    got = _spearman_against(x, y)
    rows = np.isfinite(x[:, 1])
    ref = _spearman_against(x[rows][:, [1]], y[rows])[0]
    assert abs(got[1] - ref) < 1e-9
