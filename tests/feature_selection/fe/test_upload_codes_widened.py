"""Integer codes go up in the narrowest unsigned type that holds them and come back as the same device array in the wide type."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


def _spy(monkeypatch):
    """Record the dtype and bytes of every host array that goes up."""
    seen = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record, then upload."""
        if isinstance(a, np.ndarray):
            seen.append((a.dtype, a.nbytes))
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    return seen


@pytest.mark.parametrize("hi, expect", [(200, np.uint8), (255, np.uint8), (256, np.uint16), (65535, np.uint16), (65536, np.int64)])
def test_the_transfer_carries_the_narrowest_type_and_the_device_array_is_wide(monkeypatch, hi, expect):
    """A matrix whose largest code is ``hi`` crosses the bus as ``expect``; the result equals the wide upload."""
    from mlframe.feature_selection.filters._device_blocks import upload_codes_widened

    rows = np.random.default_rng(1).integers(0, hi + 1, (4, 3000)).astype(np.int64)
    rows[0, 0] = hi
    seen = _spy(monkeypatch)
    dev = upload_codes_widened(cp, rows, cp.int64)
    assert dev.dtype == cp.int64
    assert [d for d, _ in seen] == [np.dtype(expect)]
    np.testing.assert_array_equal(cp.asnumpy(dev), rows)


def test_a_list_of_vectors_becomes_the_rows_and_a_negative_code_goes_up_wide(monkeypatch):
    """A sequence of equal-length vectors is stacked as the rows; a negative code keeps the wide transfer."""
    from mlframe.feature_selection.filters._device_blocks import upload_codes_widened

    vecs = [np.arange(500, dtype=np.int64) % 7 for _ in range(3)]
    seen = _spy(monkeypatch)
    dev = upload_codes_widened(cp, vecs, cp.int32)
    assert dev.dtype == cp.int32 and dev.shape == (3, 500)
    assert seen[0][0] == np.uint8
    np.testing.assert_array_equal(cp.asnumpy(dev), np.stack(vecs))
    seen.clear()
    neg = np.array([-1, 2, 3], dtype=np.int32)
    out = upload_codes_widened(cp, neg, cp.int32)
    assert seen[0][0] == np.int32
    np.testing.assert_array_equal(cp.asnumpy(out), neg)
    assert upload_codes_widened(cp, np.zeros(0, dtype=np.int32), cp.int32).shape == (0,)
