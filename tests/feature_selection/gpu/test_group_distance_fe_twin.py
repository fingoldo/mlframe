"""Device group KL and group Wasserstein-1 match the host ``_kl_from_bin_counts`` and ``_wasserstein1`` for each group, for two seeds; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._group_distance_fe import _kl_from_bin_counts, _wasserstein1
from mlframe.feature_selection.filters._group_distance_fe_twin_gpu import kl_from_bin_counts_dev, wasserstein1_groups_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=3000, G=6, B=10):
    """A global column with a shift per group, the group ids, the per-group bin counts and the global histogram."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    gid = rng.integers(0, G, n).astype(np.int32)
    x = x + 0.4 * gid
    tie = rng.random(n) < 0.05
    x[tie] = np.round(x[tie], 1)
    edges = np.linspace(x.min(), x.max(), B + 1)
    counts = np.zeros((G, B), dtype=np.float64)  # Intentional float64: host reference counts
    for g in range(G):
        counts[g] = np.histogram(x[gid == g], bins=edges)[0]
    ghist = np.histogram(x, bins=edges)[0].astype(np.float64)  # Intentional float64: host reference histogram
    return x, gid, G, np.sort(x), counts, ghist


@pytest.mark.parametrize("seed", [0, 1])
def test_group_kl_device_matches_host(seed):
    """``kl_from_bin_counts_dev`` gives the per-group KL divergences of the host ``_kl_from_bin_counts`` within 1e-12."""
    _needs_gpu()
    _, _, G, _, counts, ghist = _data(seed)
    host = np.array([_kl_from_bin_counts(counts[g], ghist) for g in range(G)])
    dev = kl_from_bin_counts_dev(counts, ghist)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} group KL max abs error {max_err}")
    assert max_err < 1e-12


@pytest.mark.parametrize("seed", [0, 1])
def test_group_wasserstein_device_matches_host(seed):
    """``wasserstein1_groups_dev`` gives the per-group Wasserstein-1 distances of the host ``_wasserstein1`` within 1e-9."""
    _needs_gpu()
    x, gid, G, gsorted, _, _ = _data(seed)
    host = np.array([_wasserstein1(x[gid == g], gsorted) for g in range(G)])
    dev = wasserstein1_groups_dev(x, gid, G, gsorted)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} group Wasserstein-1 max abs error {max_err}")
    assert max_err < 1e-9
