"""``edge_quantiles_f32`` selects the order statistics the honest spec's quantile edges read: the same bits as the quantiles of the radix-sorted column and the same low-cardinality verdict."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _honest_spec
from mlframe.feature_selection.filters.discretization import _quantile_radix as qr

_FRACTIONS = np.linspace(0.0, 100.0, 6) / 100.0


def _reference(col: np.ndarray, cap: int):
    """``(low cardinality, quantiles)`` from the sorted column, as the spec computed them before."""
    v = qr.radix_sorted_f32(col).astype(np.float64)
    low = 1 + int(np.count_nonzero(v[1:] != v[:-1])) <= cap
    return low, qr.quantiles_of_sorted(v, _FRACTIONS)


def _columns():
    """Continuous, heavy-tailed, tied, signed-zero and low-cardinality float32 columns of several lengths."""
    rng = np.random.default_rng(7)
    zeros = np.zeros(60000, dtype=np.float32)
    zeros[::3] = -0.0
    return {
        "normal": rng.standard_normal(100000).astype(np.float32),
        "cauchy": rng.standard_cauchy(50001).astype(np.float32),
        "rounded": np.round(rng.standard_normal(80000) * 40).astype(np.float32),
        "signed_zeros": np.r_[zeros, rng.standard_normal(500).astype(np.float32)],
        "negative": -rng.exponential(size=4096).astype(np.float32),
        "inf": np.r_[rng.standard_normal(9000), [np.inf, -np.inf] * 50].astype(np.float32),
        "32_distinct": rng.integers(0, 32, 30000).astype(np.float32),
        "33_distinct": rng.integers(0, 33, 30000).astype(np.float32),
        "constant": np.full(5000, 2.5, dtype=np.float32),
    }


@pytest.mark.parametrize("name", list(_columns()))
def test_selection_equals_the_sorted_quantiles_bit_for_bit(name):
    """Every column: the verdict and, for a continuous one, the quantile bits equal the sorted path's."""
    col = _columns()[name]
    got = qr.edge_quantiles_f32(col, _FRACTIONS, 32)
    assert got is not None
    low, full = got
    ref_low, ref = _reference(col, 32)
    assert low == ref_low
    if not low:
        assert np.array_equal(full.view(np.uint64), ref.view(np.uint64))


def test_short_or_other_vectors_are_declined():
    """A vector the radix sort hands to numpy (shorter than the radix minimum) or a non-float32 one is not selected."""
    assert qr.edge_quantiles_f32(np.ones(qr._RADIX_SORT_MIN_SIZE - 1, dtype=np.float32), _FRACTIONS, 32) is None
    assert qr.edge_quantiles_f32(np.ones(10000, dtype=np.float64), _FRACTIONS, 32) is None
    assert qr.edge_quantiles_f32(np.ones((100, 100), dtype=np.float32), _FRACTIONS, 32) is None


def test_honest_spec_takes_the_selection_route(monkeypatch):
    """The spec's float32 columns go through the selection and give the edge sets of the sorted route."""
    rng = np.random.default_rng(3)
    A = rng.standard_normal((20000, 24)).astype(np.float32)
    A[:, 3] = np.round(A[:, 3])
    X = pd.DataFrame(A, columns=[f"c{i}" for i in range(24)])
    y = (rng.random(20000) < 0.4).astype(np.int64)
    calls = []
    real = _honest_spec.edge_quantiles_f32

    def _spy(col, fractions, cap):
        """Count the selections."""
        calls.append(col.shape[0])
        return real(col, fractions, cap)

    monkeypatch.setattr(_honest_spec, "edge_quantiles_f32", _spy)
    spec = _honest_spec.build_honest_spec(X, list(X.columns), y, 4)
    assert len(calls) == 24
    for j in range(24):
        low, ref = _reference(A[:, j], _honest_spec._LOW_CARD_CAP)
        assert bool(spec["is_cont"][j]) is (not low)
        if not low:
            fb = spec["q_rf"][j, : int(spec["q_rf_len"][j])]
            assert np.array_equal(fb, np.unique(ref[1:-1]))
