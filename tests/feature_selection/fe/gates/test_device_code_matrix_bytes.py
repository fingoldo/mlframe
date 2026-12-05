"""A host matrix of bin codes crosses the bus as bytes, and the batched MI it feeds equals the int64 form."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from tests.conftest import _need_cuda

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]


def test_small_int_codes_upload_as_bytes_and_wide_ones_as_int64():
    """Codes in 0..255 of any integer dtype become a uint8 device matrix; a code above 255 or a negative one keeps int64."""
    from mlframe.feature_selection.filters._fe_batched_mi import _device_code_matrix

    rng = np.random.default_rng(0)
    small = rng.integers(0, 12, (500, 7))
    for dt in (np.int64, np.int32, np.int16, np.uint8):
        dev = _device_code_matrix(cp, small.astype(dt))
        assert dev.dtype == cp.uint8 and dev.shape == (500, 7)
        np.testing.assert_array_equal(cp.asnumpy(dev), small)
    wide = small.copy()
    wide[3, 2] = 300
    assert _device_code_matrix(cp, wide).dtype == cp.int64
    neg = small.copy()
    neg[1, 1] = -1
    assert _device_code_matrix(cp, neg).dtype == cp.int64


def test_bytes_upload_moves_an_eighth_of_the_int64_bytes(monkeypatch):
    """The host array handed to cp.asarray is one byte per code."""
    from mlframe.feature_selection.filters._fe_batched_mi import _device_code_matrix

    sizes = []
    real = cp.asarray
    monkeypatch.setattr(cp, "asarray", lambda a, *x, **k: (sizes.append(a.nbytes) if isinstance(a, np.ndarray) else None, real(a, *x, **k))[1])
    codes = np.random.default_rng(1).integers(0, 10, (2000, 5)).astype(np.int64)
    _device_code_matrix(cp, codes)
    assert sizes == [codes.size]
