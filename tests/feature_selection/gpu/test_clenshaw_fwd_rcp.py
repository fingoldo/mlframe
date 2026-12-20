"""The forward block kernel with the degree reciprocals (``clenshaw_basis_fwd_rcp``, the default): with double arithmetic it stores the values of the dividing forward kernel
``clenshaw_basis_fwd``; with the default arithmetic type (float for float32 values) it agrees with the double form to float32 rounding of the column scale."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_resident_basis as basis_mod
from mlframe.feature_selection.filters import _gpu_resident_basis_factories as factories


def _double_acc(monkeypatch):
    """Pin the recurrence arithmetic to double (the strict criterion dtype)."""
    monkeypatch.setattr(factories, "acc_dtype", lambda real: np.float64)


def _block(monkeypatch, Z, basis, degrees, rcp):
    """The forward block of ``Z`` with the reciprocal kernel switched on or off."""
    monkeypatch.setenv("MLFRAME_CLENSHAW_FWD_RCP", "1" if rcp else "0")
    return basis_mod._clenshaw_basis_block_gpu(cp, Z, basis, degrees)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("basis", sorted(basis_mod._BASIS_ID))
@pytest.mark.parametrize("degrees", [[1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 3], [0, 4]])
def test_reciprocal_block_equals_the_dividing_block(monkeypatch, dtype, basis, degrees):
    """Double arithmetic, every basis and degree set: the reciprocal block equals the dividing one to one float32 ulp, and almost every value is the same bit for bit."""
    _double_acc(monkeypatch)
    rng = np.random.default_rng(5)
    Z = cp.asarray((rng.exponential(1.0, (3000, 9)) if basis == "laguerre" else rng.uniform(-1, 1, (3000, 9))).astype(dtype))
    ref = _block(monkeypatch, Z, basis, degrees, rcp=False)
    new = _block(monkeypatch, Z, basis, degrees, rcp=True)
    assert new.shape == ref.shape and new.dtype == ref.dtype
    np.testing.assert_allclose(cp.asnumpy(new), cp.asnumpy(ref), rtol=2e-7 if dtype == np.float32 else 1e-14, atol=0)
    assert int(cp.count_nonzero(new != ref)) <= max(1, new.size // 100000)


@pytest.mark.parametrize("basis", sorted(basis_mod._BASIS_ID))
@pytest.mark.parametrize("degrees", [[1, 2, 3, 4, 5, 6, 7, 8, 9], [2, 3]])
def test_float_arithmetic_agrees_with_double_to_float32_rounding(monkeypatch, basis, degrees):
    """The default float arithmetic for float32 values: every value within 4e-6 of the column's largest magnitude of the double-arithmetic block (measured 1.5e-6 at degree 9)."""
    rng = np.random.default_rng(5)
    Z = cp.asarray((rng.exponential(1.0, (3000, 9)) if basis == "laguerre" else rng.uniform(-1, 1, (3000, 9))).astype(np.float32))
    assert np.dtype(factories.acc_dtype(np.float32)) == np.float32
    got = cp.asnumpy(basis_mod._clenshaw_basis_block_gpu(cp, Z, basis, degrees)).astype(np.float64)
    _double_acc(monkeypatch)
    ref = cp.asnumpy(basis_mod._clenshaw_basis_block_gpu(cp, Z, basis, degrees)).astype(np.float64)
    scale = np.maximum(np.abs(ref).max(axis=0), 1.0)
    assert float((np.abs(got - ref) / scale).max()) <= 4e-6


def test_the_default_runs_the_reciprocal_kernel(monkeypatch):
    """With no switch set the block comes from ``clenshaw_basis_fwd_rcp``: its kernel and the reciprocal table are built by the call."""
    monkeypatch.delenv("MLFRAME_CLENSHAW_FWD_RCP", raising=False)
    monkeypatch.setattr(basis_mod, "_CLENSHAW_FWD_RCP_KERNELS", {})
    monkeypatch.setattr(basis_mod, "_DEGREE_RECIPROCALS", {})
    Z = cp.asarray(np.random.default_rng(6).uniform(-1, 1, (500, 4)).astype(np.float32))
    basis_mod._clenshaw_basis_block_gpu(cp, Z, "legendre", [2, 3])
    assert ("float", np.dtype(np.float32).str) in basis_mod._CLENSHAW_FWD_RCP_KERNELS
    (table,) = basis_mod._DEGREE_RECIPROCALS.values()
    assert table.dtype == np.float32 and float(table[3]) == float(np.float32(1.0 / 3.0))


def test_the_switch_restores_the_dividing_kernel(monkeypatch):
    """``MLFRAME_CLENSHAW_FWD_RCP=0`` runs ``clenshaw_basis_fwd``: the reciprocal kernel is never built."""
    monkeypatch.setenv("MLFRAME_CLENSHAW_FWD_RCP", "0")
    monkeypatch.setattr(basis_mod, "_CLENSHAW_FWD_RCP_KERNELS", {})
    Z = cp.asarray(np.random.default_rng(7).uniform(-1, 1, (500, 4)).astype(np.float32))
    basis_mod._clenshaw_basis_block_gpu(cp, Z, "laguerre", [1, 2, 3])
    assert basis_mod._CLENSHAW_FWD_RCP_KERNELS == {}


def test_a_high_degree_grows_the_reciprocal_table(monkeypatch):
    """A degree past the shared 64-entry table gets a longer one, so the kernel never reads past its end."""
    monkeypatch.delenv("MLFRAME_CLENSHAW_FWD_RCP", raising=False)
    monkeypatch.setattr(basis_mod, "_DEGREE_RECIPROCALS", {})
    _double_acc(monkeypatch)
    Z = cp.asarray(np.random.default_rng(8).uniform(-1, 1, (200, 3)).astype(np.float64))
    got = basis_mod._clenshaw_basis_block_gpu(cp, Z, "legendre", [70])
    monkeypatch.setenv("MLFRAME_CLENSHAW_FWD_RCP", "0")
    ref = basis_mod._clenshaw_basis_block_gpu(cp, Z, "legendre", [70])
    assert max(length for _dev, length, _t in basis_mod._DEGREE_RECIPROCALS) >= 71
    np.testing.assert_allclose(cp.asnumpy(got), cp.asnumpy(ref), rtol=1e-12, atol=1e-14)
