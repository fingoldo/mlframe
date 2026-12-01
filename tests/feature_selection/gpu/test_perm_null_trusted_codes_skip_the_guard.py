"""A permutation null whose codes are the pipeline's own (trusted) does not run the device range guard, and its floor and mean equal those of the guarded call."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="the resident null needs cupy")


def _inputs(n: int = 6000, seed: int = 0) -> tuple:
    """Resident candidate codes (10 bins), a binary target and a resident support of 40 strata."""
    import cupy as cp

    rng = np.random.default_rng(seed)
    x = rng.integers(0, 10, n).astype(np.int64)
    y = (rng.random(n) < 0.5).astype(np.int64)
    z = rng.integers(0, 40, n).astype(np.int64)
    return cp.asarray(x), y, cp.asarray(z)


def _run(trusted: bool, monkeypatch) -> tuple:
    """``(floor, mean, guard calls)`` of one null with resident x and z."""
    from mlframe.feature_selection.filters import _fe_batched_mi_guards as guards
    from mlframe.feature_selection.filters import _fe_cmi_perm_null_gpu as null

    calls = {"n": 0}
    real = guards._assert_codes_in_range

    def counting(arr, K, name, codes_trusted=False):
        """The real guard, counting the calls that actually check (an untrusted call)."""
        calls["n"] += 0 if codes_trusted else 1
        return real(arr, K, name, codes_trusted)

    monkeypatch.setattr(guards, "_assert_codes_in_range", counting)
    import mlframe.feature_selection.filters._fe_batched_mi as batched

    monkeypatch.setattr(batched, "_assert_codes_in_range", counting)
    x, y, z = _inputs()
    floor, mean = null.conditional_perm_null_gpu(x, y, z, order=None, z_rank=None, n_permutations=25, quantile=0.95, seed=3, salt=1, codes_trusted=trusted)
    return float(floor), float(mean), calls["n"]


def test_trusted_null_skips_the_guard_and_gives_the_same_numbers(monkeypatch):
    """Same floor and mean with and without the guard; the trusted call makes no guard check at all, the untrusted one at least one."""
    guarded = _run(False, monkeypatch)
    trusted = _run(True, monkeypatch)
    assert guarded[2] >= 1 and trusted[2] == 0
    assert trusted[0] == guarded[0] and trusted[1] == guarded[1]
