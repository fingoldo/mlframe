"""``finite_quantile`` equals ``np.quantile`` value for value (continuous, tied, constant, heavy-tailed, signed-zero columns; both float types), ``dense_relabel`` equals unique + searchsorted,
and ``_quantile_bin`` of a large column keeps its partition."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _fast_host_quantile as Q
from mlframe.feature_selection.filters._fast_host_ops import dense_relabel

_N = 300_000


def _column(kind: str, rng: np.random.Generator) -> np.ndarray:
    """A float64 column of ``_N`` finite values of the named shape."""
    if kind == "normal":
        return rng.standard_normal(_N)
    if kind == "ties":
        return np.round(rng.standard_normal(_N) * 5)
    if kind == "constant":
        return np.full(_N, 3.0)
    if kind == "heavy":
        return rng.standard_cauchy(_N)
    if kind == "signed_zero":
        return np.where(rng.random(_N) < 0.5, -0.0, 0.0)
    return np.exp(rng.standard_normal(_N) * 8)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["normal", "ties", "constant", "heavy", "signed_zero", "lognormal"])
def test_finite_quantile_equals_numpy(kind, dtype):
    """Every shape and both float types give numpy's quantiles exactly, for deciles, the extremes only and a fine grid."""
    a = _column(kind, np.random.default_rng(3)).astype(dtype)
    for qs in (np.linspace(0.0, 1.0, 11), np.array([0.0, 0.5, 1.0]), np.linspace(0.0, 1.0, 101)):
        np.testing.assert_array_equal(Q.finite_quantile(a, qs), np.quantile(a, qs))


def test_finite_quantile_small_and_integer_columns_use_numpy():
    """A column under the size floor or of an integer type goes to numpy and returns its values."""
    rng = np.random.default_rng(4)
    qs = np.linspace(0.0, 1.0, 11)
    small = rng.standard_normal(1_000)
    np.testing.assert_array_equal(Q.finite_quantile(small, qs), np.quantile(small, qs))
    ints = rng.integers(0, 100, _N)
    np.testing.assert_array_equal(Q.finite_quantile(ints, qs), np.quantile(ints, qs))


def test_finite_quantile_kernel_path_runs_on_a_continuous_column(monkeypatch):
    """The parallel kernels, not numpy, serve a continuous column above the floor (a spy on numpy's quantile sees no call)."""
    assert Q._self_check(np.float32)  # the one-off comparison with numpy runs before the spy
    calls = []
    real = np.quantile
    monkeypatch.setattr(np, "quantile", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    a = np.random.default_rng(5).standard_normal(_N).astype(np.float32)
    qs = np.linspace(0.0, 1.0, 11)
    got = Q.finite_quantile(a, qs)
    assert calls == []
    np.testing.assert_array_equal(got, real(a, qs))


@pytest.mark.parametrize("ids", [np.array([3, 3, 7, 1, 7, 9], dtype=np.int64), np.arange(5, dtype=np.int16), np.array([-4, 2, -4, 100], dtype=np.int64), np.array([5], dtype=np.int64)])
def test_dense_relabel_equals_unique_and_searchsorted(ids):
    """Small integer vectors, negative values and a single element give unique + searchsorted."""
    uniq, labels = dense_relabel(ids)
    np.testing.assert_array_equal(uniq, np.unique(ids))
    np.testing.assert_array_equal(labels, np.searchsorted(np.unique(ids), ids))


def test_dense_relabel_wide_range_falls_back_to_numpy():
    """A value range beyond the occupancy table goes through unique + searchsorted."""
    ids = np.array([0, 1 << 30, 5, 1 << 30], dtype=np.int64)
    uniq, labels = dense_relabel(ids)
    np.testing.assert_array_equal(uniq, np.unique(ids))
    np.testing.assert_array_equal(labels, np.searchsorted(np.unique(ids), ids))


def test_quantile_bin_of_a_large_column_matches_numpy_edges():
    """The equi-frequency codes of a 300k-row column equal the codes from numpy's quantile edges."""
    from mlframe.feature_selection.filters._mi_greedy_cmi_fe_binning import _quantile_bin

    y = np.random.default_rng(6).standard_normal(_N)
    got = _quantile_bin(y, 10)
    a = y.astype(np.float32)
    edges = np.unique(np.quantile(a, np.linspace(0.0, 1.0, 11)))
    np.testing.assert_array_equal(got, np.searchsorted(edges[1:-1], a, side="right"))
