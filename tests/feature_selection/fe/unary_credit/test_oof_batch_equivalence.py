"""The batched out-of-fold gains and the batched form transforms of the single-column credit test match the per-form functions."""

import numpy as np

from mlframe.feature_selection.filters._unary_credit_oof_batch import apply_forms_matrix, oof_fold_gains_batch
from mlframe.feature_selection.filters._unary_credit_stats import (
    CANDIDATES,
    apply_form,
    candidate_forms,
    identity_fold_mae_single,
    oof_fold_gains,
)


def _column(seed: int, n: int = 3000):
    """A positive column, two other columns and a target with a cube-root effect, for one seed."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 4.0, n)
    others = [rng.standard_normal(n), rng.standard_normal(n)]
    y = np.cbrt(x) + 0.4 * others[0] + 0.1 * rng.standard_normal(n)
    return y, others, x


def test_apply_forms_matrix_matches_apply_form_per_form():
    """Each column of ``apply_forms_matrix`` equals ``apply_form`` of that form (closed forms and the numpy ``rankgauss`` alike)."""
    _, _, x = _column(1)
    forms = candidate_forms(x, CANDIDATES)
    got = apply_forms_matrix(forms, x)
    assert got.shape == (x.size, len(forms))
    for j, form in enumerate(forms):
        np.testing.assert_allclose(got[:, j], apply_form(form, x), rtol=0.0, atol=1e-12, err_msg=form.name)


def test_candidate_forms_fill_equals_fit_form_per_form():
    """The batched ``candidate_forms`` gives every form the same median, scale and fill as ``fit_form`` fitted one by one (the fill is the median of the discovery rows' finite output)."""
    import dataclasses

    from mlframe.feature_selection.filters._unary_credit_stats import SCALE_MULTS, SCALED_FORMS
    from tests.feature_selection.gpu._ktc_oracles import fit_form

    _, _, x = _column(4)
    batched = candidate_forms(x, CANDIDATES)
    ref = []
    for name in CANDIDATES:
        for mult in SCALE_MULTS if name in SCALED_FORMS else (1.0,):
            form = fit_form(name, x, mult)
            if form is not None:
                ref.append(form if mult == 1.0 else dataclasses.replace(form, variant=True))
    assert [(f.name, f.variant) for f in batched] == [(f.name, f.variant) for f in ref]
    for a, b in zip(batched, ref):
        assert a.median == b.median and a.scale == b.scale and a.fill == b.fill, a.name


def test_oof_fold_gains_batch_matches_per_form_gains():
    """The batched ``(forms, folds)`` gains equal one ``oof_fold_gains`` call per form, to 1e-9."""
    for seed in (2, 3):
        y, others, x = _column(seed)
        forms = candidate_forms(x, CANDIDATES)
        mae_id = identity_fold_mae_single(y, others, x)
        batch = oof_fold_gains_batch(y, others, x, forms, mae_id)
        assert batch is not None
        ref = np.array([oof_fold_gains(y, others, x, f, mae_id=mae_id) for f in forms])
        assert batch.shape == ref.shape
        np.testing.assert_allclose(batch, ref, rtol=0.0, atol=1e-9)
