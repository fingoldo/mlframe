"""The non-robust basis preprocess with the per-column reciprocals (``basis_preprocess_nr_rcp``, the default) writes the values of the dividing kernel ``basis_preprocess_nr``."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_resident_basis as basis_mod


def _pre(monkeypatch, M, basis, rcp):
    """The non-robust preprocess of ``M`` with the reciprocal kernel on or off."""
    monkeypatch.setenv("MLFRAME_BASIS_PREPROCESS_RCP", "1" if rcp else "0")
    return basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, basis)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("basis", ["hermite", "legendre", "chebyshev", "laguerre"])
def test_reciprocal_preprocess_equals_the_dividing_one(monkeypatch, dtype, basis):
    """Each basis code: the same values to one ulp, almost all bit for bit, including a constant column (the guarded scale)."""
    rng = np.random.default_rng(21)
    Mh = (rng.standard_normal((5000, 40)) * rng.uniform(0.01, 100.0, 40) + rng.uniform(-1e3, 1e3, 40)).astype(dtype)
    Mh[:, 3] = 7.0
    M = cp.asarray(Mh)
    ref = _pre(monkeypatch, M, basis, rcp=False)
    new = _pre(monkeypatch, M, basis, rcp=True)
    assert new.dtype == ref.dtype and new.shape == ref.shape
    np.testing.assert_allclose(cp.asnumpy(new), cp.asnumpy(ref), rtol=2.5e-7 if dtype == np.float32 else 1e-15, atol=1e-30)
    assert int(cp.count_nonzero(new != ref)) <= max(1, new.size // 100000)


def test_the_default_runs_the_reciprocal_kernel(monkeypatch):
    """With no switch set the reciprocal kernel is the one built; ``MLFRAME_BASIS_PREPROCESS_RCP=0`` leaves it unbuilt."""
    M = cp.asarray(np.random.default_rng(22).standard_normal((300, 5)).astype(np.float32))
    monkeypatch.setattr(basis_mod, "_BASIS_PREPROCESS_NR_RCP_KERNELS", {})
    monkeypatch.setenv("MLFRAME_BASIS_PREPROCESS_RCP", "0")
    basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, "hermite")
    assert basis_mod._BASIS_PREPROCESS_NR_RCP_KERNELS == {}
    monkeypatch.delenv("MLFRAME_BASIS_PREPROCESS_RCP")
    basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, "hermite")
    assert "float" in basis_mod._BASIS_PREPROCESS_NR_RCP_KERNELS
