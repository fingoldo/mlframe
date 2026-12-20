"""The device |corr| scorer keeps the centred target of the last targets; a changed or a new target is never served from that memo."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _gpu_resident_basis as B


def _host_abs_corr(cand: np.ndarray, y: np.ndarray) -> np.ndarray:
    """|Pearson corr| of each column of ``cand`` with ``y`` in double."""
    c = cand.astype(np.float64) - cand.astype(np.float64).mean(axis=0)
    t = y.astype(np.float64) - y.astype(np.float64).mean()
    return np.abs((c * t[:, None]).sum(axis=0) / np.sqrt((c * c).sum(axis=0) * (t * t).sum()))


def test_repeated_and_changed_targets_give_the_host_values():
    """The same target twice, then a second target, then the first again: every call matches the host formula."""
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(0)
    n = 4000
    cand = rng.standard_normal((n, 12)).astype(np.float32)
    y1 = (cand[:, 0] + 0.5 * rng.standard_normal(n)).astype(np.float32)
    y2 = (cand[:, 3] - 0.3 * rng.standard_normal(n)).astype(np.float32)
    d_c, d_y1, d_y2 = cp.asarray(cand), cp.asarray(y1), cp.asarray(y2)
    for d_y, y in ((d_y1, y1), (d_y1, y1), (d_y2, y2), (d_y1, y1)):
        got = cp.asnumpy(B._gpu_batched_abs_corr(cp, d_c, d_y))
        np.testing.assert_allclose(got, _host_abs_corr(cand, y), atol=2e-5)
