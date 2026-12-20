"""A resident candidate's level count and minimum come from one ``code_range`` read, so its permutation null skips the device range guard like a host candidate's."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("cupy") is None, reason="the resident null needs cupy")


def _known(x, z=None):
    """``_known_level_counts`` of the codes ``x`` (resident or host) against a binary target and the support ``z``."""
    import cupy as cp

    from mlframe.feature_selection.filters import _fe_cmi_perm_null_gpu as null

    dx = x.astype(cp.int64, copy=False).ravel() if isinstance(x, cp.ndarray) else cp.asarray(np.asarray(x, dtype=np.int64))
    y = (np.arange(int(x.size)) % 2).astype(np.int64)
    return null._known_level_counts(cp, x, dx, y, z, False)


def test_resident_candidate_reads_its_range_once(monkeypatch):
    """A resident x of codes 0..12: width 13, validated, from one ``code_range`` call and no ``max`` reduction."""
    import cupy as cp

    from mlframe.feature_selection.filters import _code_range_gpu as R

    calls = []
    real = R.code_range

    def spy(cp_, a):
        """The real ``code_range``, recording each call."""
        calls.append(int(a.size))
        return real(cp_, a)

    monkeypatch.setattr(R, "code_range", spy)
    x = cp.asarray(np.arange(5000) % 13)
    kx, ky, kz, validated = _known(x, z=np.arange(5000) % 7)
    assert (kx, ky, kz, validated) == (13, 2, 7, True)
    assert calls == [5000]


def test_negative_resident_code_is_not_validated():
    """A resident x holding a negative code keeps the device guard (not validated); its width is still its maximum plus one."""
    import cupy as cp

    host = np.arange(5000) % 13
    host[77] = -2
    kx, _, _, validated = _known(cp.asarray(host))
    assert kx == 13 and validated is False


def test_unaligned_view_reads_the_maximum_and_stays_unvalidated():
    """A view 8 bytes into its allocation is not taken by the kernel: the maximum is read as before and the minimum is unknown, so the guard still runs."""
    import cupy as cp

    full = cp.asarray((np.arange(5001) % 13).astype(np.int64))  # int64 already: ``astype(copy=False)`` keeps the offset view
    assert int(full[1:].data.ptr) % 16
    kx, _, _, validated = _known(full[1:])
    assert kx == 13 and validated is False


def test_resident_null_equals_the_host_null_without_a_guard_check(monkeypatch):
    """Resident and host x with a host support give the same floor and mean, and the resident call no longer runs an untrusted guard check."""
    import cupy as cp

    from mlframe.feature_selection.filters import _fe_batched_mi as batched
    from mlframe.feature_selection.filters import _fe_batched_mi_guards as guards
    from mlframe.feature_selection.filters import _fe_cmi_perm_null_gpu as null

    calls = {"n": 0}
    real = guards._assert_codes_in_range

    def counting(arr, K, name, codes_trusted=False):
        """The real guard, counting the calls that actually check (an untrusted call)."""
        calls["n"] += 0 if codes_trusted else 1
        return real(arr, K, name, codes_trusted)

    monkeypatch.setattr(guards, "_assert_codes_in_range", counting)
    monkeypatch.setattr(batched, "_assert_codes_in_range", counting)
    rng = np.random.default_rng(0)
    x = rng.integers(0, 10, 6000).astype(np.int64)
    y = (rng.random(6000) < 0.5).astype(np.int64)
    z = rng.integers(0, 40, 6000).astype(np.int64)
    order = np.argsort(z, kind="stable")
    z_rank = np.concatenate(([0.0], np.cumsum(np.diff(z[order]) != 0))).astype(np.float64)  # dense stratum index over the z-sorted positions
    kw = dict(order=order, z_rank=z_rank, n_permutations=25, quantile=0.95, seed=3, salt=1)
    host = null.conditional_perm_null_gpu(x, y, z, **kw)
    host_calls = calls["n"]
    resident = null.conditional_perm_null_gpu(cp.asarray(x), y, z, **kw)
    assert calls["n"] == host_calls == 0
    assert float(resident[0]) == float(host[0]) and float(resident[1]) == float(host[1])
