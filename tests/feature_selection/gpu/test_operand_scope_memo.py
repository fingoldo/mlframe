"""The operand-scope memo: a statistic of a registered operand is computed once per routing sweep, and the sweep's choices are the ones it made computing every statistic per basis."""

import numpy as np
import pytest

from mlframe.feature_selection.filters import _operand_scope_memo as memo


def test_outside_a_scope_every_call_computes():
    """No scope: ``memoised`` is a plain call."""
    a = np.zeros(3)
    calls = []
    for _ in range(2):
        memo.memoised("k", a, lambda: calls.append(1))
    assert len(calls) == 2


def test_a_registered_operand_is_computed_once_and_others_every_time():
    """Inside a scope the operand and what ``register`` adds are memoised per kind; an unregistered array (a candidate matrix) is not, so the memo never holds it."""
    a, b, c = np.zeros(3), np.ones(3), np.full(3, 2.0)
    calls = []

    def f(tag):
        """Record the call and return its tag."""
        calls.append(tag)
        return tag

    with memo.operand_scope(a):
        memo.register(b)
        assert [memo.memoised("k", a, lambda: f("a")) for _ in range(3)] == ["a"] * 3
        assert memo.memoised(("k", 2), a, lambda: f("a2")) == "a2"
        assert [memo.memoised("k", b, lambda: f("b")) for _ in range(2)] == ["b"] * 2
        assert [memo.memoised("k", c, lambda: f("c")) for _ in range(2)] == ["c"] * 2
    assert calls == ["a", "a2", "b", "c", "c"]
    calls.clear()
    memo.memoised("k", a, lambda: f("after"))
    assert calls == ["after"]


def test_a_nested_scope_joins_the_outer_one():
    """An inner scope adds its arrays to the enclosing one: what the inner call memoised serves the outer caller afterwards, and everything ends with the outer scope."""
    a, b = np.zeros(2), np.ones(2)
    calls = []
    with memo.operand_scope(a):
        with memo.operand_scope(b):
            memo.memoised("k", a, lambda: calls.append("a inner"))
            memo.memoised("k", b, lambda: calls.append("b inner"))
        memo.memoised("k", a, lambda: calls.append("a outer"))
        memo.memoised("k", b, lambda: calls.append("b outer"))
    memo.memoised("k", b, lambda: calls.append("b after"))
    assert calls == ["a inner", "b inner", "b after"]


def test_routing_then_the_cell_build_take_the_heavy_tail_verdict_once():
    """A caller's scope around the routing sweep and the evaluation of the chosen bases of the same block: one heavy-tail verdict, and the cells equal those built without the scope."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _gpu_resident_basis as g

    rng = np.random.default_rng(32)
    n, K = 5000, 24
    Mh = rng.standard_normal((n, K)).astype(np.float32)
    Mh[:, ::4] = rng.standard_t(1.5, (n, K // 4)).astype(np.float32)
    M = cp.asarray(Mh)
    y = cp.asarray((Mh[:, 0] ** 2 + rng.standard_normal(n)).astype(np.float32))
    bases = ["hermite", "legendre", "chebyshev", "laguerre", "fourier", "rbf", "sigmoid", "pade"]
    calls = []
    real = g._detect_heavy_tail_batched

    def counted(cp_, A):
        """Count a heavy-tail verdict and whether it was taken of the operand."""
        calls.append(A is M)
        return real(cp_, A)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(g, "_detect_heavy_tail_batched", counted)
        with memo.operand_scope(M):
            chosen = g._gpu_route_bases_batched(cp, M, y, bases, [1, 2], robust_axis=True)
            cand, meta = g._gpu_evaluate_basis_matrix(cp, M, chosen, [1, 2], robust_axis=True)
        assert calls == [True]
        ref, ref_meta = g._gpu_evaluate_basis_matrix(cp, M, chosen, [1, 2], robust_axis=True)
    assert meta == ref_meta
    assert bool(cp.all((cand == ref) | (cp.isnan(cand) & cp.isnan(ref))))


def test_the_routing_sweep_takes_each_statistic_once_and_routes_the_same():
    """Eight bases over one block: the column-moment passes over the operand drop from seven (the centring of the four polynomial bases, fourier, pade, rbf) to one, those over the centred
    copies from four to one, the decile centres from two to one, and the chosen bases equal those of the sweep without the memo."""
    cp = pytest.importorskip("cupy")
    from mlframe.feature_selection.filters import _column_moments_fused_gpu as cmf
    from mlframe.feature_selection.filters import _gpu_resident_basis as g
    from mlframe.feature_selection.filters.hermite_fe import _nonpoly_cells_gpu as npc

    rng = np.random.default_rng(31)
    n, K = 6000, 40
    Mh = rng.standard_normal((n, K)).astype(np.float32)
    yh = (np.sin(Mh[:, 0] * 2) + Mh[:, 1] ** 2 + 0.1 * rng.standard_normal(n)).astype(np.float32)
    M, y = cp.asarray(Mh), cp.asarray(yh)
    bases = ["hermite", "legendre", "chebyshev", "laguerre", "fourier", "rbf", "sigmoid", "pade"]

    moments, quantiles = [], []
    real_moments, real_quantiles = cmf.column_moments, npc._quantile_columns

    def count_moments(cp_, A, **kw):
        """Count a column-moment pass and whether it read the operand itself."""
        moments.append(A is M)
        return real_moments(cp_, A, **kw)

    def count_quantiles(cp_, A, fr):
        """Count a decile selection."""
        quantiles.append(id(A))
        return real_quantiles(cp_, A, fr)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cmf, "column_moments", count_moments)
        mp.setattr(npc, "_quantile_columns", count_quantiles)
        got = g._gpu_route_bases_batched(cp, M, y, bases, [1, 2, 3], robust_axis=False)
        with_memo = (len(moments), sum(moments), len(quantiles))
        moments.clear(); quantiles.clear()
        mp.setattr(g, "operand_scope", lambda *a: memo.operand_scope())  # an empty scope: nothing registered, every statistic recomputed
        ref = g._gpu_route_bases_batched(cp, M, y, bases, [1, 2, 3], robust_axis=False)
        without_memo = (len(moments), sum(moments), len(quantiles))
    assert got == ref
    assert (with_memo[1], without_memo[1]) == (1, 7)
    assert (with_memo[2], without_memo[2]) == (1, 2)
    assert without_memo[0] - with_memo[0] == 6 + 3  # six passes over M and three over the centred copies
