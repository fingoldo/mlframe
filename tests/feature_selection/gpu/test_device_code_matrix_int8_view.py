"""A resident int8 code matrix reaches the histogram kernels as a byte view (no int64 copy); the MI equals the int64 form's and a negative code is still rejected."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    cp.cuda.runtime.getDeviceCount()
except Exception:  # pragma: no cover - no device
    pytest.skip("no CUDA device", allow_module_level=True)

from mlframe.feature_selection.filters._fe_batched_mi import _device_code_matrix, batched_cmi_gpu


def test_int8_matrix_is_viewed_not_copied():
    """The device matrix shares the int8 buffer and reads as uint8."""
    x = cp.asarray(np.random.default_rng(0).integers(0, 10, (500, 7)).astype(np.int8))
    X = _device_code_matrix(cp, x)
    assert X.dtype == cp.uint8 and X.data.ptr == x.data.ptr


@pytest.mark.parametrize("with_z", [False, True])
@pytest.mark.parametrize("kx", [0, 12, 200])
def test_mi_equals_the_int64_form(with_z, kx):
    """Marginal and conditional MI, with the width given (below and above 128) or inferred: identical to the int64 codes."""
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.integers(0, 12, (n, 9)).astype(np.int8)
    y = rng.integers(0, 3, n).astype(np.int64)
    z = rng.integers(0, 4, n).astype(np.int64) if with_z else None
    kw = dict(kx=kx) if kx else {}
    got = batched_cmi_gpu(cp.asarray(x), y, z, **kw)
    want = batched_cmi_gpu(cp.asarray(x.astype(np.int64)), y, z, **kw)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("kx", [0, 12, 200])
def test_negative_code_still_rejected(kx):
    """A -1 code in an int8 matrix raises the range error (it reads as 255 through the view)."""
    x = np.random.default_rng(2).integers(0, 12, (400, 3)).astype(np.int8)
    x[5, 1] = -1
    kw = dict(kx=kx) if kx else {}
    with pytest.raises(ValueError):
        batched_cmi_gpu(cp.asarray(x), np.zeros(400, dtype=np.int64), None, **kw)
