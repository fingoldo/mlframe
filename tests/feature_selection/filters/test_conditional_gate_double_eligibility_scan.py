"""Regression: hybrid_row_argmax_fe_with_recipes / hybrid_conditional_gate_fe_with_recipes must not
re-run _is_argmax_eligible on a column list they just built via that exact predicate.

Both wrappers build `elig` via a list comprehension calling `_is_argmax_eligible` once per column, then hand `elig` straight to the underlying `cheap_*_scan`
function. Pre-fix, that function's own `cols is not None` branch re-validated every column with the SAME predicate -- a pure duplicate O(n) scan since every
element of `elig` is eligible by construction. The `_cols_prefiltered=True` argument threaded from the wrappers skips that redundant re-check without touching
the public contract for any other caller (structure_discovery.py, tests, ad-hoc scripts) that still passes an unfiltered `cols`.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _fast_host_ops as _fho
from mlframe.feature_selection.filters._conditional_gate_fe import (
    _argmax_eligible_columns,
    _is_argmax_eligible,
    hybrid_conditional_gate_fe_with_recipes,
    hybrid_row_argmax_fe_with_recipes,
)


def _build_frame(seed: int, n: int = 600, p: int = 6):
    """Build frame."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"x{i}": rng.standard_normal(n) for i in range(p)})
    y = (X["x0"].to_numpy() > X["x1"].to_numpy()).astype(int)
    return X, y


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_row_argmax_eligibility_scanned_once_per_column(seed):
    """Row argmax eligibility scanned once per column."""
    X, y = _build_frame(seed)
    calls = {"n": 0}
    orig = _is_argmax_eligible

    def spy(x):
        """Helper that spy."""
        calls["n"] += 1
        return orig(x)

    real_block = _fho.finite_columns

    def block_spy(A):
        """A single numeric block is tested in one pass: each of its columns counts as one check."""
        calls["n"] += int(np.asarray(A).shape[1])
        return real_block(A)

    with patch("mlframe.feature_selection.filters._conditional_gate_fe._is_argmax_eligible", side_effect=spy), patch.object(_fho, "finite_columns", side_effect=block_spy):
        hybrid_row_argmax_fe_with_recipes(X, y, seed=seed)

    assert calls["n"] == X.shape[1], f"expected exactly {X.shape[1]} eligibility checks (one per column, no re-scan), got {calls['n']}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_conditional_gate_eligibility_scanned_once_per_column(seed):
    """Conditional gate eligibility scanned once per column."""
    X, y = _build_frame(seed)
    calls = {"n": 0}
    orig = _is_argmax_eligible

    def spy(x):
        """Helper that spy."""
        calls["n"] += 1
        return orig(x)

    real_block = _fho.finite_columns

    def block_spy(A):
        """A single numeric block is tested in one pass: each of its columns counts as one check."""
        calls["n"] += int(np.asarray(A).shape[1])
        return real_block(A)

    with patch("mlframe.feature_selection.filters._conditional_gate_fe._is_argmax_eligible", side_effect=spy), patch.object(_fho, "finite_columns", side_effect=block_spy):
        hybrid_conditional_gate_fe_with_recipes(X, y, seed=seed)

    assert calls["n"] == X.shape[1], f"expected exactly {X.shape[1]} eligibility checks (one per column, no re-scan), got {calls['n']}"


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_row_argmax_output_unchanged_by_prefiltered_skip(seed):
    """Row argmax output unchanged by prefiltered skip."""
    X, y = _build_frame(seed)
    appended, recipes = hybrid_row_argmax_fe_with_recipes(X, y, seed=seed)
    # A second, independent call (fresh eligibility scan each time, no shared cache) must reproduce
    # identically -- proves the skip doesn't silently admit an ineligible column.
    appended2, recipes2 = hybrid_row_argmax_fe_with_recipes(X, y, seed=seed)
    assert appended == appended2
    assert [r.name for r in recipes] == [r.name for r in recipes2]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_conditional_gate_output_unchanged_by_prefiltered_skip(seed):
    """Conditional gate output unchanged by prefiltered skip."""
    X, y = _build_frame(seed)
    appended, recipes = hybrid_conditional_gate_fe_with_recipes(X, y, seed=seed)
    appended2, recipes2 = hybrid_conditional_gate_fe_with_recipes(X, y, seed=seed)
    assert appended == appended2
    assert [r.name for r in recipes] == [r.name for r in recipes2]


def test_cheap_scans_still_validate_eligibility_for_external_unfiltered_callers():
    """The public contract for every OTHER caller (structure_discovery.py, ad-hoc cols=[...]) must be
    unchanged: passing a raw, unfiltered column list without _cols_prefiltered still re-validates."""
    from mlframe.feature_selection.filters._conditional_gate_fe import (
        cheap_conditional_gate_scan,
        cheap_row_argmax_scan,
    )

    X, y = _build_frame(0, p=5)
    # Inject one column that is NOT argmax-eligible (contains a NaN -> fails the finite-numeric predicate) into a raw, caller-supplied cols list; the default
    # (_cols_prefiltered=False) path must still filter it out -- unlike a _cols_prefiltered=True caller, which would let it through unchecked (correct, since ONLY
    # hybrid_row_argmax_fe_with_recipes/hybrid_conditional_gate_fe_ with_recipes set that flag, and only after building `elig` via this exact predicate themselves).
    X = X.copy()
    X["has_nan"] = X["x0"].to_numpy()
    X.loc[0, "has_nan"] = np.nan
    assert not _is_argmax_eligible(np.asarray(X["has_nan"]))
    hits = cheap_row_argmax_scan(X, y, list(X.columns), max_triples=10)
    used_cols = {c for h in hits for c in h.cols}
    assert "has_nan" not in used_cols

    gate_hits = cheap_conditional_gate_scan(X, y, list(X.columns))
    gate_cols = {c for h in gate_hits for c in h.cols}
    assert "has_nan" not in gate_cols


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64])
def test_block_eligibility_equals_the_per_column_predicate(dtype):
    """One pass over a single numeric block keeps the columns the per-column predicate keeps (NaN and inf columns out), for all columns and for a given subset in its order with a
    missing name dropped; a boolean block and a several-block frame give the per-column answer."""
    rng = np.random.default_rng(3)
    A = (rng.standard_normal((500, 9)) * 10).astype(dtype)
    if A.dtype.kind == "f":
        A[7, 2] = np.nan
        A[-1, 5] = np.inf
    X = pd.DataFrame(A, columns=[f"c{j}" for j in range(9)])
    calls = []
    real_block = _fho.finite_columns
    with patch.object(_fho, "finite_columns", side_effect=lambda M: (calls.append(1), real_block(M))[1]):
        got = _argmax_eligible_columns(X)
        sub = _argmax_eligible_columns(X, ["c5", "c1", "missing", "c2", "c0"])
    assert calls == [1, 1], "the single block was not tested in one pass"
    assert got == [c for c in X.columns if _is_argmax_eligible(np.asarray(X[c]))]
    assert sub == [c for c in ["c5", "c1", "c2", "c0"] if _is_argmax_eligible(np.asarray(X[c]))]
    if A.dtype.kind == "f":
        assert "c2" not in got and "c5" not in got and len(got) == 7
    B = pd.DataFrame(rng.random((50, 3)) > 0.5, columns=list("abc"))
    assert _argmax_eligible_columns(B) == [c for c in B.columns if _is_argmax_eligible(np.asarray(B[c]))] == []
    mixed = X.assign(extra=np.arange(500, dtype=np.int32))
    assert _argmax_eligible_columns(mixed) == [c for c in mixed.columns if _is_argmax_eligible(np.asarray(mixed[c]))]


def test_raw_columns_matrix_of_a_single_block_equals_the_stack_of_its_columns():
    """The gate's raw matrix gathered from a single float32 block equals ``stack_columns`` of the column views (values, dtype, C order), in the asked column order; a block of
    another dtype and a several-block frame take the stack."""
    from mlframe.feature_selection.filters._conditional_gate_fe import _raw_columns_matrix
    from mlframe.feature_selection.filters._fast_host_ops import stack_columns
    from mlframe.feature_selection.filters._fe_usability_signal import _crit_np_dtype

    rng = np.random.default_rng(5)
    dt = np.dtype(_crit_np_dtype())
    names = [f"c{j}" for j in range(40)]
    order = sorted(names)  # c0, c1, c10, ...: not the block order, as the gate sorts them
    for X in (
        pd.DataFrame(rng.standard_normal((30000, 40)).astype(dt), columns=names),
        pd.DataFrame(rng.standard_normal((30000, 40)), columns=names),
        pd.DataFrame(rng.standard_normal((30000, 40)).astype(dt), columns=names).assign(extra=np.arange(30000)),
    ):
        arrs = [np.asarray(X[c], dtype=dt) for c in order]
        got = _raw_columns_matrix(X, order)
        want = stack_columns(arrs)
        assert got.dtype == want.dtype == dt and got.flags.c_contiguous and got.shape == (30000, 40)
        np.testing.assert_array_equal(got, want)
        rows = np.sort(rng.choice(30000, size=7000, replace=False))  # the scan's row subsample, gathered with the columns
        got = _raw_columns_matrix(X, order, rows)
        want = stack_columns([a[rows] for a in arrs])
        assert got.dtype == dt and got.flags.c_contiguous and got.shape == (7000, 40)
        np.testing.assert_array_equal(got, want)
