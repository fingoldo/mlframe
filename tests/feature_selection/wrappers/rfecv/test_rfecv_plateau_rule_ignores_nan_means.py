"""The ``plateau`` subset-size rule must skip sizes whose CV mean is NaN instead of letting them derail the scan."""

from types import SimpleNamespace

import numpy as np

from mlframe.feature_selection.wrappers.rfecv._one_se_band import split_rule_band
from mlframe.feature_selection.wrappers.rfecv._stability_select import _pick_best_idx_by_rule


def test_plateau_with_nan_mean_in_the_middle_picks_the_flat_onset():
    """A NaN size between valid ones must not push the pick to the largest N."""
    checked = np.array([0, 2, 4, 6, 8])
    mean = np.array([0.1, 0.80, np.nan, 0.80, 0.80])
    std = np.array([0.0, 0.01, 0.01, 0.01, 0.01])
    fake = SimpleNamespace(_per_fold_scores={}, cv_results_={})
    rule, band = split_rule_band("plateau")
    idx = _pick_best_idx_by_rule(fake, rule, band, mean, checked > 0, checked, checked, mean, std, 0.0)
    assert int(checked[idx]) == 2
