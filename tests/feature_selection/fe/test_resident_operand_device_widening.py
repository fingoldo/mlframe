"""A host column asked for in a wider dtype crosses the bus in its own dtype and is widened on the device: the same values, the same cache entry, fewer bytes."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _fe_resident_operands as R


@pytest.fixture(autouse=True)
def _fresh():
    """Start and end with an empty operand table."""
    R.clear_fe_resident_operands()
    yield
    R.clear_fe_resident_operands()


def _spy(monkeypatch):
    """Record the dtype and size of every host array that goes up."""
    seen = []
    real = cp.asarray

    def spy(a, *args, **kw):
        """Record, then upload."""
        if isinstance(a, np.ndarray):
            seen.append((a.dtype, int(a.size)))
        return real(a, *args, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    return seen


def test_a_float32_column_asked_as_float64_goes_up_as_float32_with_the_same_values(monkeypatch):
    """One column and a block of columns: the host arrays that go up are float32, the device arrays are float64 and equal the host widening."""
    rng = np.random.default_rng(0)
    cols = [rng.standard_normal(5000).astype(np.float32) for _ in range(4)]
    seen = _spy(monkeypatch)
    one = R.resident_operand(cols[0], "x", dtype=np.float64)
    many = R.resident_operands(cols[1:], dtype=np.float64)
    assert len(many) == 3
    assert one.dtype == cp.float64 and all(m.dtype == cp.float64 for m in many)
    # the block's split into its columns uploads one table of their device addresses (uint64, one per column): not column data
    data = [(d, size) for d, size in seen if not (d == np.uint64 and size == len(many))]
    assert data and all(d == np.float32 for d, _ in data)
    assert sum(size for _, size in data) == 4 * 5000, "every column went up once, as float32"
    np.testing.assert_array_equal(cp.asnumpy(one), cols[0].astype(np.float64))
    for got, want in zip(many, cols[1:]):
        np.testing.assert_array_equal(cp.asnumpy(got), want.astype(np.float64))
    again = R.resident_operand(cols[0], "x", dtype=np.float64)
    assert again is one


def test_a_non_exact_or_large_conversion_keeps_the_host_side_cast(monkeypatch):
    """int32 to float32 is not exact, and an operand over the pair bound is converted on the host: the upload is the target dtype."""
    seen = _spy(monkeypatch)
    ints = np.arange(3000, dtype=np.int32)
    out = R.resident_operand(ints, "i", dtype=np.float32)
    assert out.dtype == cp.float32 and seen[-1][0] == np.float32
    monkeypatch.setattr(R, "_DEVICE_WIDEN_MAX_BYTES", 1000)
    big = np.ones(3000, dtype=np.float32)
    out = R.resident_operand(big, "b", dtype=np.float64)
    assert out.dtype == cp.float64 and seen[-1][0] == np.float64
