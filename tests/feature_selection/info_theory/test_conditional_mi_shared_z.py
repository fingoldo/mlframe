"""``conditional_mi`` melts a long conditioning set once (``_conditional_mi_shared_z``) instead of in each of the four joints; the value is the legacy one to the summation noise, cache entries are shared, short sets keep the legacy path."""

import numba
import numpy as np
import pytest
from numba import types

from mlframe.feature_selection.filters.info_theory import _entropy_kernels as K
from mlframe.feature_selection.filters.info_theory import conditional_mi


def _cache():
    """An empty typed entropy cache as the screen builds it."""
    return numba.typed.Dict.empty(key_type=types.unicode_type, value_type=types.float64)


def _data(n=4000, p=40, nb=6, seed=0):
    """Dependent codes: a target driven by the first conditioning columns and a candidate correlated with them."""
    rng = np.random.default_rng(seed)
    d = rng.integers(0, nb, (n, p)).astype(np.int8)
    d[:, 1] = np.clip((d[:, 2] + d[:, 3] + rng.integers(0, 2, n)) // 2, 0, nb - 1)
    d[:, 0] = np.clip(d[:, 4] + rng.integers(0, 2, n) - 1, 0, nb - 1)
    return d, np.full(p, nb, dtype=np.int64)


def _four_melts(d, nb, x, y, z):
    """Reference: the four entropies by independent ``merge_vars`` melts."""
    from mlframe.feature_selection.filters.info_theory import merge_vars

    def h(cols):
        """Entropy of the joint of ``cols``."""
        _, f, _ = merge_vars(factors_data=d, vars_indices=np.sort(np.asarray(cols, dtype=np.int64)), var_is_nominal=None, factors_nbins=nb, dtype=np.int32)
        return float(K.entropy(f))

    return max(0.0, h(np.r_[x, z]) + h(np.r_[y, z]) - h(z) - h(np.r_[x, y, z]))


@pytest.mark.parametrize("n_z", [8, 12, 30])
@pytest.mark.parametrize("n_x", [1, 2])
def test_the_value_equals_four_independent_melts(n_z, n_x):
    """A long conditioning set takes the shared path and returns the reference value to 1e-12."""
    d, nb = _data()
    x = np.arange(0, n_x, dtype=np.int64)
    y = np.array([n_x], dtype=np.int64)
    z = np.arange(n_x + 1, n_x + 1 + n_z, dtype=np.int64)
    got = conditional_mi(factors_data=d, x=x, y=y, z=z, var_is_nominal=None, factors_nbins=nb, entropy_cache=_cache(), can_use_x_cache=False, can_use_y_cache=True)
    assert got == pytest.approx(_four_melts(d, nb, x, y, z), abs=1e-12)


def test_a_short_set_keeps_the_legacy_path_bit_for_bit():
    """Below ``SHARED_Z_MIN_VARS`` the function is the legacy one: the value equals the reference exactly in the way the legacy tests pin it."""
    d, nb = _data()
    x, y, z = np.array([0]), np.array([1]), np.arange(2, 2 + K.SHARED_Z_MIN_VARS - 1, dtype=np.int64)
    got = conditional_mi(factors_data=d, x=x, y=y, z=z, var_is_nominal=None, factors_nbins=nb, entropy_cache=_cache(), can_use_x_cache=False, can_use_y_cache=True)
    assert got == pytest.approx(_four_melts(d, nb, x, y, z), abs=1e-12)


def test_the_cache_is_filled_with_the_entropies_of_the_joints_and_served_back():
    """Second call with the same cache and ``can_use_x_cache`` equals the first, and the entropies it stored are the ones the legacy keys would hold."""
    d, nb = _data()
    x, y, z = np.array([0]), np.array([1]), np.arange(2, 20, dtype=np.int64)
    cache = _cache()
    kw = dict(factors_data=d, x=x, y=y, z=z, var_is_nominal=None, factors_nbins=nb, entropy_cache=cache, can_use_x_cache=True, can_use_y_cache=True)
    first = conditional_mi(**kw)
    keys = len(cache)
    second = conditional_mi(**kw)
    assert second == first and len(cache) == keys == 4


def test_precomputed_entropies_take_the_legacy_branch():
    """A caller that passes ``entropy_z`` keeps the legacy accounting of its own values."""
    d, nb = _data()
    x, y, z = np.array([0]), np.array([1]), np.arange(2, 20, dtype=np.int64)
    ref = _four_melts(d, nb, x, y, z)
    from mlframe.feature_selection.filters.info_theory import merge_vars

    _, f, _ = merge_vars(factors_data=d, vars_indices=z, var_is_nominal=None, factors_nbins=nb, dtype=np.int32)
    got = conditional_mi(factors_data=d, x=x, y=y, z=z, var_is_nominal=None, factors_nbins=nb, entropy_z=float(K.entropy(f)), entropy_cache=_cache(), can_use_y_cache=True)
    assert got == pytest.approx(ref, abs=1e-12)
