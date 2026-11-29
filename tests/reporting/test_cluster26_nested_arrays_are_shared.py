"""26-F21: arrays inside a dataclass spec (and lists / dicts of them) cross the process boundary as shared-memory descriptors, not as pickled bytes."""

import dataclasses

import numpy as np

from mlframe.reporting import _async_render as ar
from mlframe.reporting._shared_arrays import SharedArrayDescriptor, SharedArrayPool


@dataclasses.dataclass(frozen=True)
class _Spec:
    """A frozen spec with a big array, a list of arrays and a plain field."""

    title: str
    x: np.ndarray
    extra: list


def test_map_nested_returns_same_object_without_arrays():
    """No array anywhere: the argument is passed through untouched."""
    spec = _Spec("t", None, [1, 2])
    assert ar._map_nested(spec, lambda v: v) is spec


def test_nested_arrays_round_trip_through_descriptors():
    """Share every array of a frozen spec, resolve them back in the 'worker', and get equal values; the caller's spec is not modified."""
    pool = SharedArrayPool()
    try:
        big = np.arange(1000, dtype=np.float64)
        spec = _Spec("t", big, [np.ones(5), "keep"])
        descs = []

        def share(v):
            """Replace each ndarray with a descriptor."""
            if isinstance(v, np.ndarray):
                d = pool.share(v)
                descs.append(d)
                return d
            return v

        shared = ar._map_nested(spec, share)
        assert shared is not spec and spec.x is big
        assert isinstance(shared.x, SharedArrayDescriptor) and isinstance(shared.extra[0], SharedArrayDescriptor)
        assert shared.extra[1] == "keep" and len(descs) == 2

        out = ar._process_entry(lambda s: (s.x.copy(), s.extra[0].copy(), s.title), (shared,), {}, descs)[0]
        np.testing.assert_array_equal(out[0], big)
        np.testing.assert_array_equal(out[1], np.ones(5))
        assert out[2] == "t"
    finally:
        for d in descs:
            pool.release(d)
        pool.close()
