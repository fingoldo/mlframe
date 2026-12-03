"""Device MDLP permutation-null gains match the host ``_permutation_null_gain_njit`` for two seeds and two class counts; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._mdlp_validated_split import _permutation_null_gain_njit
from mlframe.feature_selection.filters._mdlp_validated_split_twin_gpu import permutation_null_gain_dev


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=400, C=3):
    """A sorted continuous column and labels that carry a weak step, with ties in the labels."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.normal(size=n))
    y = np.where(x < 0.2, 0, rng.integers(0, C, n)).astype(np.int32)
    y = np.where(rng.random(n) < 0.3, rng.integers(0, C, n), y).astype(np.int32)
    return x, y


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("C", [2, 3])
def test_permutation_null_gain_device_matches_host(seed, C):
    """``permutation_null_gain_dev`` matches the host ``_permutation_null_gain_njit`` for two or three classes within 1e-9."""
    _needs_gpu()
    x, y = _data(seed, C=C)
    P = 40
    host = np.asarray(_permutation_null_gain_njit(x, y.copy(), C, 5, P, seed))
    dev = permutation_null_gain_dev(x, y, C, 5, P, seed)
    assert dev is not None
    max_err = float(np.max(np.abs(host - dev)))
    print(f"seed {seed} classes {C} max abs error {max_err}")
    assert max_err < 1e-9
