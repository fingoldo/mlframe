"""The order-1 maxT floor scored in candidate blocks (host gather of a block overlapping the device's previous block) equals the whole-pool resident floor."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _permutation_null as PN
from mlframe.feature_selection.filters import _permutation_null_pipelined as PP
from mlframe.feature_selection.filters import _permutation_null_resident_ktc as KTC

_REAL_FLOOR, _REAL_PIPELINED = PN.maxt_floor, PP.pipelined_order1_floor_maxes


def _pool(seed: int, n: int, k: int, n_y: int):
    """``k`` code columns of mixed bin counts, a few tied to the target, and the target in the last column."""
    rng = np.random.default_rng(seed)
    nbins = rng.integers(2, 9, size=k + 1).astype(np.int64)
    nbins[-1] = n_y
    data = np.empty((n, k + 1), dtype=np.int8)
    for j in range(k + 1):
        data[:, j] = rng.integers(0, nbins[j], size=n)
    for j in range(0, k, 7):
        data[:, j] = np.minimum(data[:, -1] % nbins[j] + (rng.random(n) < 0.3), nbins[j] - 1)
    return data, nbins


@pytest.fixture
def resident(monkeypatch):
    """The resident null chosen and the bit-set backend forced, small blocks so a test pool splits into several."""
    monkeypatch.setattr(KTC, "permnull_use_resident", lambda *a, **k: True)
    monkeypatch.setenv("MLFRAME_PERMNULL_BITS", "1")
    monkeypatch.setattr(PP, "_MIN_BLOCK", 16)


def _floor_maxes(monkeypatch, data, nbins, k, pipelined: bool, seed: int):
    """The floor and the maxima it took, with or without the blocked path, plus whether the blocked path answered."""
    seen, answered = {}, []
    real_floor, real_pp = _REAL_FLOOR, _REAL_PIPELINED

    def _capture(maxes, q):
        """Keep the maxima."""
        seen["maxes"] = np.array(maxes)
        return real_floor(maxes, q)

    def _pp(*a, **kw):
        """The blocked path, or none."""
        out = real_pp(*a, **kw) if pipelined else None
        answered.append(out is not None)
        return out

    monkeypatch.setattr(PN, "maxt_floor", _capture)
    monkeypatch.setattr(PP, "pipelined_order1_floor_maxes", _pp)
    floor = PN.pooled_permutation_null_gain_floor(data, nbins, np.arange(k), k, n_permutations=40, random_seed=seed)
    return floor, seen["maxes"], answered


@pytest.mark.parametrize("seed,n,k,n_y", [(0, 3000, 70, 2), (1, 4097, 133, 3), (2, 2500, 97, 5)])
def test_blocked_floor_equals_the_whole_pool_floor(resident, monkeypatch, seed, n, k, n_y):
    """Same maxima and floor, and the blocked path did answer (several blocks)."""
    data, nbins = _pool(seed, n, k, n_y)
    whole, whole_maxes, a0 = _floor_maxes(monkeypatch, data, nbins, k, False, seed)
    blocked, blocked_maxes, a1 = _floor_maxes(monkeypatch, data, nbins, k, True, seed)
    assert a0 == [False] and a1 == [True]
    np.testing.assert_array_equal(blocked_maxes, whole_maxes)
    assert blocked == whole


def test_a_code_outside_its_bins_raises(resident):
    """A candidate code at its bin count raises as the whole-pool path does."""
    data, nbins = _pool(3, 2000, 64, 2)
    data[5, 40] = nbins[40]
    with pytest.raises(ValueError, match="outside"):
        PN.pooled_permutation_null_gain_floor(data, nbins, np.arange(64), 64, n_permutations=10, random_seed=0)


def test_a_small_pool_takes_the_whole_pool_path(monkeypatch):
    """Below two minimum blocks the blocked path declines."""
    monkeypatch.setattr(KTC, "permnull_use_resident", lambda *a, **k: True)
    data, nbins = _pool(4, 2000, 40, 2)
    y = np.ascontiguousarray(data[:, 40]).astype(np.int64)
    out = PP.pipelined_order1_floor_maxes(data, nbins, np.arange(40), 40, 2, 1 / 2000, 2000, 2, True, np.uint8, 10, y, np.int32, 0)
    assert out is None
