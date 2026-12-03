"""Device permutation-null residue MI matches the host ``residue_mi_per_perm``."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._modulus_perm_null import residue_mi_per_perm
from mlframe.feature_selection.filters._modulus_perm_null_twin_gpu import residue_mi_per_perm_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def test_perm_mi_device_matches_host():
    """Device permutation-null residue MI matches the host ``residue_mi_per_perm`` to within 1e-10 over 64 permutations."""
    _needs_gpu()
    rng = np.random.default_rng(3)
    n = 5000
    r = rng.standard_normal(n)
    y = rng.integers(0, 4, n)
    yi_perms = np.stack([rng.permutation(y) for _ in range(64)]).astype(np.int64)
    host = residue_mi_per_perm(r, yi_perms, 8)
    dev = residue_mi_per_perm_dev(r, yi_perms, 8)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"modulus perm null max abs error {max_err:.3e}")
    assert max_err < 1e-10, f"max abs error {max_err}"
