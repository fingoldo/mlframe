"""``packed_f32_argsort`` gives the stable order of ``cupy.argsort`` per row, ties and signed zeros included."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._device_sort_safe import packed_f32_argsort


def test_equals_stable_argsort_with_ties_negatives_and_signed_zeros():
    """Rows with heavy ties, negative values, ``-0.0`` and ``0.0`` mixed, infinities."""
    rng = np.random.default_rng(0)
    x = rng.integers(-5, 6, (7, 3000)).astype(np.float32)
    x[1, ::7] = -0.0
    x[2, 5::11] = 0.0
    x[3] = rng.standard_normal(3000).astype(np.float32) * 1e6
    x[4, 10] = np.inf
    x[4, 20] = -np.inf
    xd = cp.asarray(x)
    got = cp.asnumpy(packed_f32_argsort(cp, xd))
    for j in range(x.shape[0]):
        want = np.argsort(x[j], kind="stable")
        assert np.array_equal(got[j], want), j
