"""The packed sort route serves short 2-D float32 sorts of a handful of vectors or more, with the order and values of the library sort."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _device_sort_safe as ds
from tests.feature_selection.gpu._gpu_support import require_device


def _matrix(cp, vectors: int, length: int):
    """A float32 device matrix with ties, both zeros, an infinity and a NaN in the first vector."""
    rng = np.random.default_rng(7)
    m = np.round(rng.normal(size=(vectors, length)), 1).astype(np.float32)
    m[0, 1] = -0.0
    m[0, 2] = 0.0
    m[0, 3] = np.inf
    m[0, 4] = -np.inf
    m[0, 5] = np.nan
    return cp.asarray(m)


@pytest.mark.parametrize("vectors,length", [(8, 5000), (64, 30000), (200, 20000)])
def test_short_vector_argsort_and_sort_equal_the_library_sort(monkeypatch, vectors, length):
    """The packed order is the library's stable order and the packed value sort is the library's, for lengths below the per-vector minimum."""
    cp = require_device()
    a = _matrix(cp, vectors, length)
    calls = []
    real = ds.packed_f32_argsort
    monkeypatch.setattr(ds, "packed_f32_argsort", lambda c, x: calls.append(1) or real(c, x))
    order = ds.device_argsort(a, axis=1)
    values = ds.device_sort(a, axis=1)
    assert len(calls) == 2
    want_order = cp.argsort(a, axis=1)
    assert bool((order == want_order).all())
    assert bool(cp.array_equal(values, cp.sort(a, axis=1), equal_nan=True))


@pytest.mark.parametrize("vectors", [1, 2, 3])
def test_few_short_vectors_stay_with_the_library(monkeypatch, vectors):
    """Two or three short vectors tie with the library sort, so the packed route is not taken for them."""
    cp = require_device()
    a = _matrix(cp, vectors, 20000)
    calls = []
    real = ds.packed_f32_argsort
    monkeypatch.setattr(ds, "packed_f32_argsort", lambda c, x: calls.append(1) or real(c, x))
    ds.device_argsort(a, axis=1)
    ds.device_sort(a, axis=1)
    assert calls == []
