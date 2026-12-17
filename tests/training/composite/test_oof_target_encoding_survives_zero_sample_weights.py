"""Target-encoding keeps its out-of-fold training forward when some sample weights are zero."""

from __future__ import annotations

import numpy as np

from mlframe.training.composite.transforms import get_transform
from mlframe.training.composite.transforms._call_gateway import call_transform


def _bed():
    """200 rows over 5 categories with a category-dependent level, 10 of them zero-weighted."""
    rng = np.random.default_rng(0)
    groups = rng.integers(0, 5, 400)
    y = 10.0 * groups + rng.normal(0, 3, 400)
    w = np.ones(400)
    w[:10] = 0.0
    return y, groups, w


def test_train_forward_is_out_of_fold_with_zero_weights():
    """The fit's fingerprint covers the whole batch, so forward(y_train) is encoded out of fold, not against the full-train encoding that contains each row's own y."""
    y, groups, w = _bed()
    transform = get_transform("target_encoding_residual")
    params = call_transform(transform, "fit", y, np.zeros_like(y), groups=groups, sample_weight=w)
    assert "train_fingerprint" in params
    t_train = call_transform(transform, "forward", y, np.zeros_like(y), params, groups=groups)
    enc_full = np.array([params["encoding"][str(g)] for g in groups])
    assert not np.allclose(t_train, y - enc_full), "the train T equals the in-sample encoding residual: the out-of-fold path was not taken"


def test_unweighted_fit_is_unchanged():
    """Without zero weights the same out-of-fold forward applies."""
    y, groups, _w = _bed()
    transform = get_transform("target_encoding_residual")
    params = call_transform(transform, "fit", y, np.zeros_like(y), groups=groups)
    t_train = call_transform(transform, "forward", y, np.zeros_like(y), params, groups=groups)
    enc_full = np.array([params["encoding"][str(g)] for g in groups])
    assert not np.allclose(t_train, y - enc_full)

def test_zero_weight_rows_get_the_full_train_encoding_and_kept_rows_their_own_oof():
    """Zero-weight rows carried no mass in the fit: they get the full-train encoding; the kept rows equal the out-of-fold encoding of the kept subset alone."""
    from mlframe.training.composite.transforms import _unique_group_labels
    from mlframe.training.composite.transforms.categorical import _oof_encoding

    y, groups, w = _bed()
    transform = get_transform("target_encoding_residual")
    params = call_transform(transform, "fit", y, np.zeros_like(y), groups=groups, sample_weight=w)
    t_train = call_transform(transform, "forward", y, np.zeros_like(y), params, groups=groups)
    enc_full = np.array([params["encoding"][str(g)] for g in groups])
    np.testing.assert_allclose(t_train[:10], y[:10] - enc_full[:10], rtol=0, atol=1e-12)
    uniq, inv = _unique_group_labels(groups[10:])
    want = y[10:] - _oof_encoding(y[10:], inv, uniq.size, float(params["smoothing"]), int(params["oof_folds"]))
    np.testing.assert_allclose(t_train[10:], want, rtol=0, atol=1e-12)
