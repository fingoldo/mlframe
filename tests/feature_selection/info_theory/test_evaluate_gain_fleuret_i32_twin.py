"""``evaluate_gain_fleuret_i32`` returns what ``evaluate_gain`` returns, the conditional-gain step calls it, and the incremental revisit list equals a full rescan."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from mlframe.feature_selection.filters import evaluation as EV
from mlframe.feature_selection.filters._confirm_predictor_score import _left_to_visit, _still_to_visit
from mlframe.feature_selection.filters._numba_utils import evaluate_gain, evaluate_gain_fleuret_i32
from mlframe.feature_selection.filters._numba_utils_typed_containers import new_unicode_f64_dict


def _data(seed: int = 0, n: int = 600):
    """Six int32 code columns: the candidate 0 depends on 1 and 2, the target is column 5."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 4, size=(n, 6)).astype(np.int32)
    data[:, 5] = (data[:, 0] + data[:, 1] + rng.integers(0, 2, size=n)) % 4
    return data, np.full(6, 4, dtype=np.int32)


def _caches():
    """Fresh entropy, conditional-MI and JMIM caches plus a hit counter."""
    return new_unicode_f64_dict(), new_unicode_f64_dict(), new_unicode_f64_dict(), np.zeros(1, dtype=np.int64)


_GRID = list(
    itertools.product(
        (1, 2),  # interactions order
        (-1.0, 0.5),  # extra-knowledge multiplier
        (None, -1.0e9, 0.02, 10.0),  # best gain
        (-1, 0),  # last checked k
        (False, True),  # confidence mode
        ((False, False, False, False), (True, False, False, False), (False, True, True, False), (False, True, False, False), (False, False, False, True)),
    )
)


@pytest.mark.parametrize("order,ekm,best,last_k,confidence,flags", _GRID)
def test_the_twin_returns_what_evaluate_gain_returns(order, ekm, best, last_k, confidence, flags):
    """Every return value and the cache contents match, for each order, multiplier, best gain, resume point, mode and SU/JMIM/discount/MM switch."""
    use_su, use_jmim, discount, use_mm = flags
    data, nbins = _data()
    X, y = np.array([0], dtype=np.int64), np.array([5], dtype=np.int64)
    sel = np.array([1, 2, 3], dtype=np.int64)
    ref_c, twin_c = _caches(), _caches()
    ref = evaluate_gain(
        5.0, last_k, 0.3, X, y, 1, best, data, nbins, sel, "fleuret", "fleuret", order, ekm, 0.01, *ref_c, True, True, np.int32, confidence, 2, use_su, use_jmim,
        discount, use_mm,
    )
    twin = evaluate_gain_fleuret_i32(
        5.0, last_k, 0.3, X, y, 1, best, data, nbins, sel, True, order, ekm, 0.01, *twin_c, True, True, confidence, 2, use_su, use_jmim, discount, use_mm,
    )
    assert ref[:3] == twin[:3]
    assert (ref[3] is None) == (twin[3] is None)
    if ref[3] is not None:
        np.testing.assert_array_equal(ref[3], twin[3])
    assert len(ref_c) >= 4 and len(twin_c) >= 4
    assert [dict(a) for a in ref_c[:3]] == [dict(b) for b in twin_c[:3]]
    assert ref_c[3][0] == twin_c[3][0]


def test_the_conditional_gain_step_calls_the_twin(monkeypatch):
    """The step's numba call goes through the int32 twin with the fleuret answer as a bool, and its gain equals the generic kernel's."""
    data, nbins = _data(1)
    seen = []
    real = EV.evaluate_gain_fleuret_i32

    def _spy(*a):
        """Record the bool the step passes."""
        seen.append(a[10])
        return real(*a)

    monkeypatch.setattr(EV, "evaluate_gain_fleuret_i32", _spy)
    expected = np.zeros(6)
    gain, _reasons, done = EV._conditional_gain_step(
        0, (0,), (5,), 1, None, data, nbins, [1, 2], {}, expected, 0.3, "pld", "fleuret", 1, -1.0, -1.0, new_unicode_f64_dict(), new_unicode_f64_dict(), None, None
    )
    assert seen == [True] and not done
    ref = evaluate_gain(
        1.0e10, -1, 0.3, np.array([0]), np.array([5]), 1, None, data, nbins, np.array([1, 2], dtype=np.int64), "pld", "fleuret", 1, -1.0, -1.0, *_caches(),
        True, True, np.int32, False, EV.MAX_CONFIRMATION_CAND_NBINS, False, False, False, False,
    )
    assert gain == ref[1] == expected[0]


@pytest.mark.parametrize("seed", range(6))
def test_the_incremental_revisit_equals_a_full_rescan(seed):
    """Walking with ``_still_to_visit`` after each rise of the best visits the same positions as rescanning every later position with ``_left_to_visit``."""
    rng = np.random.default_rng(seed)
    n = 400
    stored = rng.random(n)
    stored[rng.random(n) < 0.2] = np.nan
    gains = rng.random(n) * 1.2

    def walk(incremental: bool) -> list:
        """The positions visited, the best rising to each visited gain above it."""
        best = 0.05
        todo, k, visited = _left_to_visit(stored, best, 0, n), 0, []
        while k < len(todo):
            pos = int(todo[k])
            k += 1
            if stored[pos] <= best:
                continue
            visited.append(pos)
            if gains[pos] > best:
                best = gains[pos]
                todo = _still_to_visit(stored, best, todo, k, pos + 1, n) if incremental else _left_to_visit(stored, best, pos + 1, n)
                k = 0
        return visited

    full = walk(False)
    assert len(full) > 5
    assert walk(True) == full


def test_the_incremental_revisit_from_a_range_rescans():
    """A ``range`` to-do list (no best yet) is rescanned in full, as before."""
    stored = np.array([0.1, 0.5, np.nan, 0.9])
    np.testing.assert_array_equal(_still_to_visit(stored, 0.4, range(0, 4), 1, 1, 4), _left_to_visit(stored, 0.4, 1, 4))
