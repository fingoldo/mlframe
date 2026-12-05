"""The batched device fold fits of the interaction credit agree with the host fold statistics, and the host path stays selectable through KTC."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _unary_credit_folds_gpu as folds_gpu
from mlframe.feature_selection.filters._unary_credit_interaction import _block, _interaction_base, oof_squared_errors_interaction
from mlframe.feature_selection.filters._unary_credit_stats import CANDIDATES, apply_form, candidate_forms, fold_mae


@pytest.fixture(autouse=True)
def _double_gram(monkeypatch):
    """These tests pin the device fold fits to the host at double precision; the float32 Gram is checked in its own test."""
    monkeypatch.setattr(folds_gpu, "GRAM_FLOAT32", False)


def _case(seed=5, n=1500):
    """A column, two other columns and a target with a cube-root effect, for the fold fits."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.5, 4.0, n)
    mains = [rng.standard_normal(n), rng.standard_normal(n)]
    basis = rng.standard_normal((n, 3))
    y = np.cbrt(x) + 0.3 * mains[0] + 0.2 * basis[:, 0] + 0.1 * rng.standard_normal(n)
    return y, mains, x, basis


def test_device_fold_mae_matches_the_host_fold_mae_for_every_form():
    """Each form's per-fold out-of-fold MAE equals ``fold_mae`` on the host design ``[1, mains, basis, f(x) block]``."""
    y, mains, x, basis = _case()
    forms = candidate_forms(x, CANDIDATES)
    base = _interaction_base(y, mains, basis)
    blocks = np.stack([_block(apply_form(f, x), basis) for f in forms])
    mae, _sq, ok = folds_gpu.fold_fits_dev(cp.asarray(y), cp.asarray(base), cp.asarray(blocks))
    mae, ok = cp.asnumpy(mae), cp.asnumpy(ok)
    for k, f in enumerate(forms):
        if not ok[k]:
            continue
        host = fold_mae(y, np.column_stack([base, blocks[k]]))
        np.testing.assert_allclose(mae[k], host, rtol=1e-7, atol=1e-10, err_msg=f"form {f.name}")


def test_device_squared_errors_match_the_host_pointwise_errors():
    """The pointwise out-of-fold squared errors equal ``oof_squared_errors_interaction`` for the forms the device solved."""
    y, mains, x, basis = _case(seed=9)
    forms = candidate_forms(x, CANDIDATES)
    base = _interaction_base(y, mains, basis)
    blocks = np.stack([_block(apply_form(f, x), basis) for f in forms])
    _mae, sq, ok = folds_gpu.fold_fits_dev(cp.asarray(y), cp.asarray(base), cp.asarray(blocks))
    sq, ok = cp.asnumpy(sq), cp.asnumpy(ok)
    for k, f in enumerate(forms):
        if not ok[k]:
            continue
        host = oof_squared_errors_interaction(y, mains, x, basis, f)
        np.testing.assert_allclose(sq[k], host, rtol=1e-6, atol=1e-10, err_msg=f"form {f.name}")


def test_host_path_is_kept_when_the_chooser_says_host(monkeypatch):
    """``MLFRAME_CREDIT_FOLDS_DEVICE=0`` keeps the host fold path: the chooser answers False whatever the size."""
    monkeypatch.setenv("MLFRAME_CREDIT_FOLDS_DEVICE", "0")
    assert folds_gpu.folds_device_chosen(10**9) is False
    monkeypatch.setenv("MLFRAME_CREDIT_FOLDS_DEVICE", "1")
    assert folds_gpu.folds_device_chosen(1) is True
