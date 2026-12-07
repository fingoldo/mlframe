"""The content probe of the hash memo reads the same elements as before, from a cached index, without copying a strided operand."""

import numpy as np

from mlframe.feature_selection.filters import _fe_resident_operands as operands


def _reference(host: np.ndarray) -> bytes:
    """The probe as it was computed per call: positions rebuilt from ``linspace`` each time."""
    n = int(host.size)
    idx = np.unique(np.linspace(0, n - 1, min(n, operands._PROBE_POINTS)).astype(np.intp))
    return bytes(host.flat[idx].tobytes())


def test_probe_bytes_equal_the_per_call_computation_for_every_layout():
    """Contiguous, strided, Fortran-ordered and 2-D operands of several lengths give the bytes the per-call computation gave."""
    r = np.random.default_rng(0)
    for n in (1, 2, 5, 257, 258, 1000, 100000):
        base = r.standard_normal(n).astype(np.float32)
        assert operands._content_probe(base) == _reference(base)
    wide = r.standard_normal((400, 6))
    assert operands._content_probe(wide[:, 2]) == _reference(wide[:, 2])
    assert operands._content_probe(np.asfortranarray(wide)) == _reference(np.asfortranarray(wide))
    assert operands._content_probe(wide) == _reference(wide)
    assert operands._content_probe(np.empty(0)) == b""


def test_probe_index_is_computed_once_per_length_and_an_in_place_refill_is_seen():
    """The index of a length is built once; a refilled element at a probed position changes the probe."""
    operands._probe_index.cache_clear()
    a = np.arange(5000, dtype=np.float64)
    first = operands._content_probe(a)
    operands._content_probe(a.copy())
    assert operands._probe_index.cache_info().misses == 1
    a[0] = -1.0
    assert operands._content_probe(a) != first
