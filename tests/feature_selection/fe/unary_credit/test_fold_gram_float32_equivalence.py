"""The float32 Gram partials of the device fold fits give the same fold errors as the double Gram, and the same ok flags.

The solve and the errors stay in double, so the only change is the rounding of the Gram sums; the test bounds it on a case with a
cube-root effect and checks the forms that the selection compares (the per-fold MAE) agree to a relative 1e-4."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _unary_credit_folds_gpu as folds_gpu
from mlframe.feature_selection.filters._unary_credit_interaction import _block, _interaction_base
from mlframe.feature_selection.filters._unary_credit_stats import CANDIDATES, apply_form, candidate_forms

from .test_unary_credit_folds_gpu import _case


def _fits(gram_float32: bool, monkeypatch):
    """Per-fold MAE and ok flags of every form's device fold fit with the Gram in float32 (``gram_float32``) or in double."""
    y, mains, x, basis = _case(seed=11, n=4000)
    forms = candidate_forms(x, CANDIDATES)
    base = _interaction_base(y, mains, basis)
    blocks = np.stack([_block(apply_form(f, x), basis) for f in forms])
    monkeypatch.setattr(folds_gpu, "GRAM_FLOAT32", gram_float32)
    mae, _sq, ok = folds_gpu.fold_fits_dev(cp.asarray(y), cp.asarray(base), cp.asarray(blocks))
    return cp.asnumpy(mae), cp.asnumpy(ok)


def test_float32_gram_matches_the_double_gram_fold_mae(monkeypatch):
    """Per-fold MAE of every form agrees with the double Gram to a relative 1e-4, and the solve flags are identical."""
    mae64, ok64 = _fits(False, monkeypatch)
    mae32, ok32 = _fits(True, monkeypatch)
    assert np.array_equal(ok64, ok32)
    rel = np.abs(mae32 - mae64) / np.maximum(np.abs(mae64), 1e-300)
    assert float(rel.max()) <= 1e-4, f"max relative MAE difference {rel.max():.3e}"
