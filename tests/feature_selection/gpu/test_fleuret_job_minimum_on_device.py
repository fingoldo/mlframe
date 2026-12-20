"""The permutation gains of the Fleuret confirmation reduce over the conditioning sets on the device and copy back one double per job, equal to the host reduction."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._fleuret_confirm_gpu import _job_minimum_term, _term


def _stats(jobs: int, n_z: int, n: int, seed: int) -> np.ndarray:
    """Plausible nine statistics per (job, Z): sums of p ln p (non-positive) and occupied-cell counts."""
    rng = np.random.default_rng(seed)
    s = -rng.uniform(0.2, 3.0, size=(jobs, n_z, 5))
    k = rng.integers(1, 60, size=(jobs, n_z, 4)).astype(np.float64)
    return np.ascontiguousarray(np.concatenate([s, k], axis=2))


@pytest.mark.parametrize("statistic", ["cmi", "mm", "su", "jmim"])
@pytest.mark.parametrize("discount_only", [False, True])
def test_device_job_minimum_equals_host(statistic, discount_only):
    """Bit-equal to ``_term(...).min(axis=1)`` for every statistic, with and without existing selections (the power)."""
    jobs, n_z, n = 37, 4, 5000
    stats = _stats(jobs, n_z, n, 0)
    ne = np.repeat(np.array([0, 1, 2], dtype=np.int64), 13)[:jobs]
    host = _term(stats, n, statistic, ne, discount_only).min(axis=1)
    got = _job_minimum_term(cp, cp.asarray(stats), n, statistic, ne, discount_only)
    assert got.shape == (jobs,)
    assert np.array_equal(got, host)
