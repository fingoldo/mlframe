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


def test_prefix_scan_reference_form_matches_the_host():
    """The first device form (a block-wide prefix scan per class) is kept as the reference and agrees with the host."""
    _needs_gpu()
    from mlframe.feature_selection.filters._mdlp_validated_split_twin_gpu import permutation_null_gain_prefix_dev

    x, y = _data(3, C=3)
    host = np.asarray(_permutation_null_gain_njit(x, y.copy(), 3, 5, 20, 3))
    np.testing.assert_allclose(permutation_null_gain_prefix_dev(x, y, 3, 5, 20, 3), host, atol=1e-9)


def test_ties_in_the_column_and_float_values_keep_the_host_candidates():
    """A column with runs of equal values has no split point inside a run: the device scan skips them as the host does; the float column agrees to the type's precision."""
    _needs_gpu()
    rng = np.random.default_rng(8)
    x = np.sort(np.round(rng.normal(size=600), 1))
    y = (rng.random(600) < 0.5 + 0.2 * (x > 0)).astype(np.int32)
    host = np.asarray(_permutation_null_gain_njit(x, y.copy(), 2, 5, 30, 4))
    np.testing.assert_allclose(permutation_null_gain_dev(x, y, 2, 5, 30, 4), host, atol=1e-9)
    np.testing.assert_allclose(permutation_null_gain_dev(x, y, 2, 5, 30, 4, "float"), host, atol=1e-9)


@pytest.mark.parametrize("n,C,min_split", [(1, 2, 1), (10, 2, 5), (11, 2, 5), (50, 70, 5), (300, 1, 5)])
def test_degenerate_shapes_equal_the_host(n, C, min_split):
    """Too few rows for two sides, a single class (no entropy) and more classes than the scan holds (the prefix-scan form takes over) all equal the host."""
    _needs_gpu()
    rng = np.random.default_rng(n + C)
    x = np.sort(rng.normal(size=n))
    y = rng.integers(0, C, n).astype(np.int32)
    host = np.asarray(_permutation_null_gain_njit(x, y.copy(), C, min_split, 12, 1))
    np.testing.assert_allclose(permutation_null_gain_dev(x, y, C, min_split, 12, 1), host, atol=1e-9)


def test_ktc_entry_call_site_equals_the_host():
    """The tuner entry's call site returns the host null gains on whichever side the cache picks."""
    from mlframe.feature_selection.filters._mdlp_validated_split_ktc import _sweep_inputs, permutation_null_gain_auto

    x, y, C, ms, P, seed = _sweep_inputs({"n_samples": 3000})
    host = np.asarray(_permutation_null_gain_njit(x, y.copy(), C, ms, P, seed))
    np.testing.assert_allclose(permutation_null_gain_auto(x, y, C, ms, P, seed), host, atol=1e-9)
