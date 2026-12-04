"""Out-of-fold squared error: the njit host form equals the BLAS form, the device twin (held-out row-split kernel, the serial kernel, row blocks) equals the host."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fe_credit_parsimony as P
from mlframe.feature_selection.filters import _fe_credit_parsimony_twin_gpu as D


def _problem(n: int, k: int, seed: int = 0) -> tuple:
    """A standardised design, a noisy linear target and fold ids."""
    rng = np.random.default_rng(seed)
    design = rng.standard_normal((n, k))
    y = design @ rng.standard_normal(k) + 0.5 * rng.standard_normal(n)
    return design, y, rng.permutation(n) % P.FOLDS


@pytest.mark.parametrize("n,k", [(300, 1), (3_000, 6), (2_000, 64)])
def test_njit_host_equals_blas_form(n, k):
    """The parallel njit pass gives the BLAS form's per-row errors to round-off."""
    design, y, folds = _problem(n, k)
    np.testing.assert_allclose(P.oof_squared_error(design, y, folds), P._oof_squared_error_blas(design, y, folds), rtol=1e-9, atol=1e-12)


def test_wide_design_takes_the_blas_form(monkeypatch):
    """A design wider than the njit limit still returns the BLAS form's values."""
    design, y, folds = _problem(1_500, 8)
    monkeypatch.setattr(P, "_NJIT_MAX_COLUMNS", 4)
    np.testing.assert_array_equal(P.oof_squared_error(design, y, folds), P._oof_squared_error_blas(design, y, folds))


def _device_or_skip() -> object:
    """CuPy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception:
        pytest.skip("no CUDA device")
    return cp


@pytest.mark.parametrize("gram", ["rows", "rows_full", "serial"])
@pytest.mark.parametrize("n,k", [(2_000, 6), (5_000, 1), (1_500, 40)])
def test_device_equals_host(gram, n, k):
    """The upper-triangle, the full-entry and the serial device kernels reproduce the host errors (double precision)."""
    cp = _device_or_skip()
    design, y, folds = _problem(n, k)
    got = cp.asnumpy(D.oof_squared_error_dev(design, y, folds, P.RIDGE, P.FOLDS, "double", gram))
    np.testing.assert_allclose(got, P.oof_squared_error(design, y, folds), rtol=1e-6, atol=1e-9)


def test_device_row_blocks_equal_one_block(monkeypatch):
    """A byte budget that forces many row blocks changes nothing: the held-out sums add over blocks and the errors are written block by block."""
    cp = _device_or_skip()
    design, y, folds = _problem(4_000, 6)
    whole = cp.asnumpy(D.oof_squared_error_dev(design, y, folds, P.RIDGE, P.FOLDS))
    monkeypatch.setattr(D, "_BLOCK_BYTES", 8 * 700 * 8)
    blocked = cp.asnumpy(D.oof_squared_error_dev(design, y, folds, P.RIDGE, P.FOLDS))
    np.testing.assert_allclose(blocked, whole, rtol=1e-9, atol=1e-12)


def test_device_accepts_resident_arrays():
    """Device-resident design, target and folds give the same errors as host arrays."""
    cp = _device_or_skip()
    design, y, folds = _problem(2_500, 6)
    host_in = cp.asnumpy(D.oof_squared_error_dev(design, y, folds, P.RIDGE, P.FOLDS))
    dev_in = cp.asnumpy(D.oof_squared_error_dev(cp.asarray(design), cp.asarray(y), cp.asarray(folds), P.RIDGE, P.FOLDS))
    np.testing.assert_allclose(dev_in, host_in, rtol=1e-12, atol=1e-12)
