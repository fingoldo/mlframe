"""Parity of the entropy device twins against the host ``_entropy_kernels`` functions, on two seeds."""

import numpy as np
import pytest

from ._gpu_support import require_device

cp = require_device()

from mlframe.feature_selection.filters.info_theory._entropy_kernels import entropy, entropy_chao_shen, entropy_miller_madow
from mlframe.feature_selection.filters.info_theory._entropy_kernels_twin_gpu import entropy_chao_shen_dev, entropy_dev, entropy_miller_madow_dev


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("mo", [0, 0.01])
def test_entropy_device_matches_host(seed, mo):
    """``entropy_dev`` matches the host ``entropy`` on a random frequency vector for each ``min_occupancy`` value, within 1e-12."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 40, 300).astype(np.float64)
    freqs = counts / counts.sum()
    host = float(entropy(freqs, mo))
    dev = entropy_dev(freqs, mo)
    assert dev is not None
    err = abs(dev - host)
    print(f"entropy mo={mo} seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-12


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("mo", [0, 0.01])
def test_entropy_miller_madow_device_matches_host(seed, mo):
    """``entropy_miller_madow_dev`` matches the host ``entropy_miller_madow`` on a sparse frequency vector for each ``min_occupancy`` value, within 1e-12."""
    rng = np.random.default_rng(seed)
    n = 500
    counts = rng.integers(0, 12, 200).astype(np.float64)
    freqs = counts / counts.sum()
    host = float(entropy_miller_madow(freqs, n, mo))
    dev = entropy_miller_madow_dev(freqs, n, mo)
    assert dev is not None
    err = abs(dev - host)
    print(f"entropy_miller_madow mo={mo} seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-12


@pytest.mark.parametrize("seed", [0, 1])
def test_entropy_chao_shen_device_matches_host(seed):
    """``entropy_chao_shen_dev`` matches the host ``entropy_chao_shen`` on a sparse count vector, within a relative 1e-9."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.7, 150).astype(np.float64)
    counts[0] += 6
    freqs = counts / counts.sum()
    host = float(entropy_chao_shen(freqs, int(counts.sum())))
    dev = entropy_chao_shen_dev(freqs, int(counts.sum()))
    assert dev is not None
    err = abs(dev - host)
    print(f"entropy_chao_shen seed={seed} max_abs_err={err:.3e}")
    assert err <= 1e-9 * max(1.0, abs(host))
