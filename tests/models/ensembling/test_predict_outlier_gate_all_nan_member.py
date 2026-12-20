"""The outlier gate excludes a member with no finite prediction instead of letting it pass and poison the blend."""

import numpy as np

from mlframe.models.ensembling.predict import _compute_outlier_gate


def test_all_nan_member_is_skipped_and_real_outlier_still_caught() -> None:
    """With one all-NaN member and one real outlier among four, both are skipped."""
    rng = np.random.default_rng(1)
    base = rng.uniform(0.3, 0.7, size=(40, 2))
    good_a, good_b, outlier = base.copy(), base + 0.001, base + 0.4
    nan_member = np.full_like(base, np.nan)
    preds = [good_a, good_b, outlier, nan_member]
    skipped, _mae, _std, rel_mae, _rel_std, per_mae, _per_std = _compute_outlier_gate(preds, np.asarray(preds), 0.0, 0.0, 2.5, 2.5)
    assert 3 in skipped
    assert 2 in skipped
    assert np.isfinite(rel_mae)
    assert not np.isfinite(per_mae[3])
