"""The shared integer-column helpers: one definition, an early exit that does not change it, and a per-frame list that is reused and not stale."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mlframe.feature_selection.filters import _integer_columns as ic


def _reference_exact(x) -> bool:
    """The original exact-integer test: a full pass over the finite values."""
    a = np.asarray(x)
    if np.issubdtype(a.dtype, np.integer):
        return True
    if not np.issubdtype(a.dtype, np.floating):
        return False
    finite = a[np.isfinite(a)]
    return bool(finite.size > 0 and np.all(finite == np.floor(finite)))


def test_exact_test_matches_the_full_pass_including_a_late_fractional_value():
    """The early exit on the first rows gives the same answer as the full pass, also when the first rows are whole numbers and a fractional value comes later."""
    rng = np.random.default_rng(0)
    n = 10_000
    cases = {
        "int": rng.integers(0, 9, n),
        "whole-float": rng.integers(0, 9, n).astype(float),
        "late-fraction": np.concatenate([rng.integers(0, 9, n - 5).astype(float), [0.5, 1.25, 2.0, 3.0, 4.0]]),
        "early-fraction": np.concatenate([[0.5], rng.integers(0, 9, n - 1).astype(float)]),
        "normal": rng.normal(size=n),
        "with-nan": np.where(rng.random(n) < 0.1, np.nan, rng.integers(0, 9, n).astype(float)),
        "all-nan": np.full(n, np.nan),
        "string": np.array(["a", "b"] * (n // 2)),
    }
    for name, col in cases.items():
        assert ic.is_integer_col(col) == _reference_exact(col), name
    assert ic.is_integer_col(cases["late-fraction"]) is False


def test_noisy_integers_pass_and_the_decision_is_stable_under_row_strides():
    """A noisy integer column passes and a continuous one does not, whatever the length: above the decision rows the test reads an evenly spaced subset."""
    rng = np.random.default_rng(1)
    for n in (200, 5_000, 120_000):
        noisy = rng.integers(0, 30, n) + rng.normal(0, 0.08, n)
        assert ic.is_integer_like_col(noisy), n
        assert not ic.is_integer_like_col(rng.normal(size=n) * 5), n


def test_eligible_columns_are_remembered_per_frame(monkeypatch):
    """The second call for the same frame reads the remembered list; a different column subset only evaluates what is new."""
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"a": rng.integers(0, 9, 500), "b": rng.integers(0, 9, 500) + rng.normal(0, 0.05, 500), "c": rng.normal(size=500)})
    calls = []
    real = ic.is_integer_like_col
    monkeypatch.setattr(ic, "is_integer_like_col", lambda x: (calls.append(1), real(x))[1])
    ic._cache.clear()
    assert ic.eligible_integer_columns(X) == ["a", "b"]
    assert len(calls) == 3
    assert ic.eligible_integer_columns(X) == ["a", "b"]
    assert ic.eligible_integer_columns(X, ["b", "c"]) == ["b"]
    assert len(calls) == 3, "the remembered answer was not reused"


def test_a_changed_frame_is_not_served_a_stale_answer():
    """The same frame object with different values gets a fresh answer; a different frame with the same shape does too."""
    rng = np.random.default_rng(3)
    ic._cache.clear()
    X = pd.DataFrame({"a": rng.integers(0, 9, 500).astype(float), "b": rng.normal(size=500)})
    assert ic.eligible_integer_columns(X) == ["a"]
    X["a"] = rng.normal(size=500)  # the column stops being an integer column
    X["b"] = rng.integers(0, 9, 500).astype(float)
    assert ic.eligible_integer_columns(X) == ["b"]
    Y = pd.DataFrame({"a": rng.normal(size=500), "b": rng.integers(0, 9, 500).astype(float)})
    assert ic.eligible_integer_columns(Y) == ["b"]


def test_to_int64_rounds_floats_and_keeps_exact_integers():
    """Floats are rounded to the nearest integer, exact integers and integer dtypes are unchanged, negative values round to the nearest as well."""
    assert ic.to_int64(np.array([4.98, 5.02, -3.02, -2.6])).tolist() == [5, 5, -3, -3]
    assert ic.to_int64(np.array([0.0, 7.0, -4.0])).tolist() == [0, 7, -4]
    assert ic.to_int64(np.array([1, 2, 3], dtype=np.int32)).tolist() == [1, 2, 3]


def test_the_recommender_integral_test_is_the_shared_exact_test():
    """The meta recommender's whole-number test agrees with the shared exact test on integer, whole-float, fractional and noisy columns."""
    from mlframe.feature_selection.filters._meta_fe_recommender import _is_integral

    rng = np.random.default_rng(4)
    n = 3000
    base = rng.integers(0, 12, n)
    for col in (base, base.astype(float), base + 0.5, base + rng.normal(0, 0.05, n), rng.normal(size=n)):
        assert _is_integral(col) == ic.is_integer_col(col)


def test_a_noisy_integer_column_is_not_a_group_key_for_the_recommender():
    """Noisy integer columns are integer-structure candidates for the modular and lattice sweeps, but grouping by noisy values is meaningless: the recommender must not read one as an int-as-cat group key or an entity column."""
    from mlframe.feature_selection.filters._meta_fe_recommender import _fe_structure

    rng = np.random.default_rng(5)
    n = 2000
    exact = pd.DataFrame({"k": rng.integers(0, 30, n).astype(float)})
    noisy = pd.DataFrame({"k": rng.integers(0, 30, n) + rng.normal(0, 0.05, n)})
    assert _fe_structure(exact)["int_as_cat_group"] is True
    s = _fe_structure(noisy)
    assert s["int_as_cat_group"] is False and s["entity_col"] is False


def test_a_single_block_frame_is_checksummed_in_one_pass_with_the_per_column_values(monkeypatch):
    """A frame whose columns share one numeric block gets the checksum and fingerprint the per-column path gives (both block layouts, every word size), from one pass over the
    block: a repeat call looks up no column, and a cell changed off the 64 fingerprint rows re-evaluates its column only."""
    from mlframe.feature_selection.filters._mrmr_fingerprints import _single_block_matrix

    rng = np.random.default_rng(4)
    for dt in (np.float32, np.float64, np.int8, np.int16, np.int64, np.uint8, np.bool_):
        for order in ("C", "F"):
            A = np.asarray(rng.integers(-3, 9, (3001, 9)), dtype=dt, order=order)
            X = pd.DataFrame(A, columns=[f"c{j}" for j in range(9)], copy=False)
            M = _single_block_matrix(X)
            assert M is not None, (dt, order)
            per_column = [ic._column_checksum(np.asarray(X[c])) for c in X.columns]
            assert ic._matrix_column_checksums(M) == per_column, (dt, order)
            assert ic._matrix_column_checksums(np.ascontiguousarray(M)) == per_column, (dt, order)
            assert ic._matrix_fingerprint(M) == ic._fingerprint(X, list(X.columns)), (dt, order)

    A = rng.integers(0, 9, (5000, 6)).astype(np.float32)
    A[:, 3] = rng.normal(size=5000)
    X = pd.DataFrame(A, columns=list("abcdef"))
    ic._cache.clear()
    assert ic.eligible_integer_columns(X) == ["a", "b", "c", "e", "f"]
    looked_up: list = []
    evaluated: list = []
    real_get, real_test, real_batch = pd.DataFrame.__getitem__, ic.is_integer_like_col, ic._integer_like_verdicts
    monkeypatch.setattr(pd.DataFrame, "__getitem__", lambda self, key: (looked_up.append(key), real_get(self, key))[1])
    monkeypatch.setattr(ic, "is_integer_like_col", lambda x: (evaluated.append(1), real_test(x))[1])
    # a single float block is evaluated in one pass over its missing columns: each column handed to it counts as one evaluation
    monkeypatch.setattr(ic, "_integer_like_verdicts", lambda M, cols: (evaluated.extend(cols), real_batch(M, cols))[1])
    assert ic.eligible_integer_columns(X) == ["a", "b", "c", "e", "f"]
    assert not looked_up and not evaluated, "the repeat call did not read the remembered answer from the block checksums"
    sampled = set(np.linspace(0, 4999, num=64).astype(np.int64).tolist())
    row = next(i for i in range(5000) if i not in sampled)
    X.iloc[row, 1] = 0.5  # off the fingerprint rows: only the whole-column checksum sees it
    assert ic.eligible_integer_columns(X) == ["a", "b", "c", "e", "f"]  # one noisy value keeps b an integer-like column
    assert len(evaluated) == 1, "only the changed column is evaluated again"


def test_a_float_block_is_classified_in_one_pass_with_the_per_column_verdicts(monkeypatch):
    """The batch verdicts of a float block equal ``is_integer_like_col`` per column (exact, late fractional value, noisy, too noisy, constant, all-NaN, NaN / inf rows, an
    integer head over a continuous tail, below the minimum of finite rows) for both dtypes, both memory orders and row counts on either side of the decision subsample;
    ``eligible_integer_columns`` takes that path for a single float block."""
    rng = np.random.default_rng(11)

    def columns(n):
        """The eleven test columns at ``n`` rows, side by side."""
        late = np.round(rng.random(n) * 9)
        late[n - 5] = 0.5
        holes = np.round(rng.random(n) * 9)
        holes[::3] = np.nan
        head = rng.standard_normal(n)
        head[:2500] = np.round(head[:2500])
        with_inf = np.round(rng.random(n) * 9) + rng.normal(0, 0.01, n)
        with_inf[5] = np.inf
        return np.stack(
            [rng.standard_normal(n), np.round(rng.standard_normal(n) * 5), np.round(rng.standard_normal(n) * 5) + rng.normal(0, 0.01, n),
             np.round(rng.standard_normal(n) * 5) + rng.normal(0, 0.2, n), np.full(n, 3.0), np.full(n, np.nan), late, holes, head, with_inf,
             np.full(n, 2.0) + rng.normal(0, 0.01, n)],
            axis=1,
        )

    for n in (30, 60, 2000, 20000, 20001, 50003):
        for dt in (np.float32, np.float64):
            M = columns(n).astype(dt)
            want = [ic.is_integer_like_col(np.ascontiguousarray(M[:, j])) for j in range(M.shape[1])]
            for layout in (np.asfortranarray(M), np.ascontiguousarray(M)):
                assert ic._integer_like_verdicts(layout, list(range(M.shape[1]))) == want, (n, dt, layout.flags.c_contiguous)
    assert any(want) and not all(want)

    X = pd.DataFrame(columns(5000).astype(np.float32), columns=[f"c{j}" for j in range(11)])
    want_cols = [c for c in X.columns if ic.is_integer_like_col(np.asarray(X[c]))]
    per_column: list = []
    real = ic.is_integer_like_col
    monkeypatch.setattr(ic, "is_integer_like_col", lambda x: (per_column.append(1), real(x))[1])
    ic._cache.clear()
    assert ic.eligible_integer_columns(X) == want_cols
    assert not per_column, "a single float block took the per-column test instead of the batch verdicts"
