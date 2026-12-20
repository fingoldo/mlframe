"""Edge-case validation of small feature-selection helpers: noise-floor grids, subset sizes, auto-tune typing, knockoff statistics, cache digests."""

import numpy as np
import pytest

from mlframe.feature_selection.shap_proxied_fs._shap_proxy_explain_cache import content_digest
from mlframe.feature_selection.varying_size_top_k_subsets import varying_size_top_k_subsets
from mlframe.feature_selection.wrappers._auto_tune import _array_fraction_signals, _target_type_and_imbalance
from mlframe.feature_selection.wrappers._knockoffs import knockoff_importance
from mlframe.feature_selection.wrappers._noise_floor import noise_floor_band, noise_floor_plateau, select_features_noise_floor


def test_noise_floor_rejects_grid_outside_the_ranking_up_front():
    """An n_grid with no entry in [1, len(ranking)] raises a clear ValueError before any CV sweep."""
    X = np.random.default_rng(0).normal(size=(60, 5))
    y = np.arange(60) % 2

    def boom():
        """Never reached: validation must fail before an estimator is built."""
        raise AssertionError("CV sweep started")

    with pytest.raises(ValueError, match="n_grid"):
        select_features_noise_floor(boom, X, y, list(range(5)), n_grid=[0, 1000])


def test_noise_floor_band_ignores_nan_fold_and_rejects_all_nan():
    """A NaN real score does not win the argmax; an all-NaN curve raises instead of returning 'keep everything'."""
    real = np.array([0.5, 0.8, np.nan, 0.8])
    perm = np.tile(np.array([0.5, 0.5, 0.5, 0.5]), (20, 1))
    assert noise_floor_band([1, 2, 3, 4], real, perm) == 2
    with pytest.raises(ValueError, match="no finite"):
        noise_floor_band([1, 2], np.array([np.nan, np.nan]), np.zeros((3, 2)))


def test_noise_floor_plateau_nan_excess_is_not_a_stop():
    """A NaN in the real curve must not be read as 'no remaining gain' at that grid point."""
    real = np.array([0.5, np.nan, 0.9, 0.9])
    perm = np.zeros((30, 4))
    n_star, star_idx, _, _ = noise_floor_plateau([1, 2, 3, 4], real, perm)
    assert star_idx != 0
    assert n_star in (3, 4)


def test_varying_size_subsets_negative_and_empty_inputs():
    """Negative sizes raise, an empty ranking gives one empty subset per size, also with diversify."""
    with pytest.raises(ValueError, match="sizes"):
        varying_size_top_k_subsets(["a", "b"], [-1])
    assert varying_size_top_k_subsets([], [3, 5], data=np.zeros((4, 0)), diversify=True) == [[], []]
    assert varying_size_top_k_subsets(["a", "b", "c"], [2]) == [["a", "b"]]


def test_content_digest_distinguishes_resplit_strings():
    """Object columns whose values are re-split between rows must not share a cache key."""
    a = np.array(["ab", "c"], dtype=object)
    b = np.array(["a", "bc"], dtype=object)
    assert content_digest(a) != content_digest(b)
    assert content_digest(a) == content_digest(a.copy())


def test_auto_tune_small_multiclass_and_string_targets():
    """A 3-class target on 40 rows is multiclass; a 100-label string target does not crash the fingerprint."""
    y = np.arange(40) % 3
    assert _target_type_and_imbalance(y, 40)[0] == "multiclass"
    labels = np.array([f"c{i % 100}" for i in range(300)], dtype=object)
    target_type, imbalance = _target_type_and_imbalance(labels, 300)
    assert target_type == "multiclass"
    assert 0.0 < imbalance <= 1.0


def test_auto_tune_array_fractions_flag_constant_and_high_card_columns():
    """ndarray input reports constant and id-like integer columns like the DataFrame path does."""
    n = 100
    X = np.column_stack([np.zeros(n, dtype=np.int64), np.arange(n, dtype=np.int64), np.arange(n) % 3])
    frac_numeric, frac_high_card, frac_constant = _array_fraction_signals(X, n, 3)
    assert frac_numeric == 1.0
    assert frac_high_card == pytest.approx(1 / 3)
    assert frac_constant == pytest.approx(1 / 3)


def test_knockoff_importance_rejects_unknown_w_statistic():
    """A typo in w_statistic raises instead of silently falling back to another importance source."""
    with pytest.raises(ValueError, match="w_statistic"):
        knockoff_importance(lambda: None, np.zeros((10, 2)), np.zeros(10), w_statistic="shapp")
