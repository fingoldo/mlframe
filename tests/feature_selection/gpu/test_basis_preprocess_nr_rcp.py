"""The non-robust basis preprocess with the per-column reciprocals (``basis_preprocess_nr_rcp``, the default) writes the values of the dividing kernel ``basis_preprocess_nr``."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_resident_basis as basis_mod
from mlframe.feature_selection.filters import _gpu_resident_basis_factories as factories


def _double_acc(monkeypatch):
    """Pin the rescaling arithmetic to double (the strict criterion dtype)."""
    monkeypatch.setattr(factories, "acc_dtype", lambda real: np.float64)


def _pre(monkeypatch, M, basis, rcp):
    """The non-robust preprocess of ``M`` with the reciprocal kernel on or off."""
    monkeypatch.setenv("MLFRAME_BASIS_PREPROCESS_RCP", "1" if rcp else "0")
    return basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, basis)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("basis", ["hermite", "legendre", "chebyshev", "laguerre"])
def test_reciprocal_preprocess_equals_the_dividing_one(monkeypatch, dtype, basis):
    """Double arithmetic, each basis code: the same values to one ulp, almost all bit for bit, including a constant column (the guarded scale)."""
    _double_acc(monkeypatch)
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
    assert ("float", np.dtype(np.float32).str) in basis_mod._BASIS_PREPROCESS_NR_RCP_KERNELS


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("basis", ["hermite", "legendre", "chebyshev", "laguerre"])
def test_fused_parameters_equal_the_reference_chain_bit_for_bit(monkeypatch, dtype, basis):
    """The one-launch ``(p0, 1 / p1)`` builder gives the cast / abs / guarded-scale / divide chain's output bit for bit: ordinary, constant and near-constant columns."""
    rng = np.random.default_rng(23)
    Mh = (rng.standard_normal((4000, 37)) * rng.uniform(0.01, 100.0, 37) + rng.uniform(-1e3, 1e3, 37)).astype(dtype)
    Mh[:, 3] = 7.0
    Mh[:, 5] = 1e6 + 1e-9 * rng.standard_normal(4000)
    Mh[:, 6] = 0.0
    M = cp.asarray(Mh)
    monkeypatch.setenv("MLFRAME_BASIS_PREPROCESS_RCP", "1")
    monkeypatch.setenv("MLFRAME_BASIS_PREPROCESS_PARAMS_FUSED", "0")
    ref = cp.asnumpy(basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, basis))
    monkeypatch.setenv("MLFRAME_BASIS_PREPROCESS_PARAMS_FUSED", "1")
    got = cp.asnumpy(basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, basis))
    assert got.dtype == ref.dtype
    np.testing.assert_array_equal(got, ref)


def test_fused_parameters_are_the_default(monkeypatch):
    """With no switch the parameter kernel is the one used; the reference chain's ``guarded_scale`` is not reached."""
    monkeypatch.delenv("MLFRAME_BASIS_PREPROCESS_PARAMS_FUSED", raising=False)
    monkeypatch.delenv("MLFRAME_BASIS_PREPROCESS_RCP", raising=False)
    monkeypatch.setattr(basis_mod, "guarded_scale", lambda *a, **k: pytest.fail("reference chain reached"))
    M = cp.asarray(np.random.default_rng(24).standard_normal((300, 5)).astype(np.float32))
    out = basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, "legendre")
    assert out.shape == (300, 5)


@pytest.mark.parametrize("basis", ["hermite", "legendre", "chebyshev", "laguerre"])
def test_float_arithmetic_agrees_with_double_to_float32_rounding(monkeypatch, basis):
    """The default float arithmetic for a float32 block: every value within float32 rounding of the column scale of the double-arithmetic output."""
    rng = np.random.default_rng(25)
    Mh = (rng.standard_normal((5000, 40)) * rng.uniform(0.01, 100.0, 40) + rng.uniform(-1e3, 1e3, 40)).astype(np.float32)
    Mh[:, 3] = 7.0
    M = cp.asarray(Mh)
    assert np.dtype(factories.acc_dtype(np.float32)) == np.float32
    got = cp.asnumpy(basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, basis)).astype(np.float64)
    _double_acc(monkeypatch)
    ref = cp.asnumpy(basis_mod._gpu_basis_preprocess_nonrobust_fused(cp, M, basis)).astype(np.float64)
    scale = np.maximum(np.abs(ref).max(axis=0), 1.0)
    assert float((np.abs(got - ref) / scale).max()) <= 1e-6
