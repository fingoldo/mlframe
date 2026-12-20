"""The compiled ``bounded?`` verdict of the trig auto-application gives the numpy form's verdicts, in one parallel pass for a single-block frame."""

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _bounded_columns as bc
from mlframe.feature_selection.filters._mi_greedy_fe import iter_candidates


def _numpy_bounded(x, dtype) -> bool:
    """The numpy form the compiled verdict replaced: finite gather, range and standard deviation."""
    a = np.asarray(x, dtype=dtype)
    finite = a[np.isfinite(a)]
    if finite.size < 8:
        return False
    rng = float(finite.max() - finite.min())
    sd = float(finite.std())
    if sd <= 0.0 or not np.isfinite(rng) or rng > 100.0:
        return False
    return (rng / sd) <= 5.0


def _columns(n: int = 4000) -> dict:
    """Columns on both sides of every bound: uniform, normal, a normal with an outlier, degrees, constant, few finite values, NaN and infinities, a wide uniform."""
    rng = np.random.default_rng(7)
    normal_outlier = rng.normal(size=n)
    normal_outlier[0] = 40.0
    few = np.full(n, np.nan)
    few[:5] = [0.1, 0.4, 0.2, 0.9, 0.3]
    with_nonfinite = rng.uniform(-1, 1, n)
    with_nonfinite[::17] = np.nan
    with_nonfinite[3] = np.inf
    with_nonfinite[9] = -np.inf
    return {
        "uniform": rng.uniform(-3, 3, n),
        "normal": rng.normal(size=n),
        "normal_outlier": normal_outlier,
        "degrees": rng.uniform(0, 360, n),
        "constant": np.full(n, 2.5),
        "few_finite": few,
        "with_nonfinite": with_nonfinite,
        "bimodal": np.concatenate([rng.normal(-3, 0.3, n // 2), rng.normal(3, 0.3, n - n // 2)]),
        "all_nan": np.full(n, np.nan),
    }


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_the_single_block_pass_gives_the_numpy_verdicts_in_one_parallel_call(dtype, monkeypatch):
    """A frame held in one block of the scoring dtype is classified by one parallel kernel call, with the numpy form's verdict for each column."""
    cols = _columns()
    X = pd.DataFrame(np.column_stack(list(cols.values())).astype(dtype), columns=list(cols))
    calls = []
    kernel = bc._bounded_columns_njit

    def counted(M, idx, *a):
        """The parallel kernel, its column count recorded."""
        calls.append(len(idx))
        return kernel(M, idx, *a)

    monkeypatch.setattr(bc, "_bounded_columns_njit", counted)
    names = list(cols)[::-1]
    got = bc.bounded_columns(X, names, dtype)
    assert calls == [len(names)]
    want = [_numpy_bounded(X[c].to_numpy(), dtype) for c in names]
    assert got == want
    assert any(want) and not all(want)


def test_a_mixed_frame_is_classified_column_by_column_with_the_same_verdicts(monkeypatch):
    """A frame of several dtypes has no single matrix: each column is classified on its own, with the numpy form's verdict."""
    cols = _columns()
    X = pd.DataFrame(cols)
    X["ints"] = np.arange(len(X)) % 7
    calls = []
    monkeypatch.setattr(bc, "_bounded_columns_njit", lambda *a: calls.append(a))
    got = bc.bounded_columns(X, list(X.columns), np.float32)
    assert calls == []
    assert got == [_numpy_bounded(X[c].to_numpy(), np.float32) for c in X.columns]
    assert got[-1] is True


def test_iter_candidates_enumerates_trig_on_the_bounded_columns_only():
    """The trig transforms are enumerated on exactly the columns the numpy verdict calls bounded."""
    cols = _columns()
    X = pd.DataFrame(cols).astype(np.float32)
    trig = {c for (c,), t in iter_candidates(X, include_binary=False) if t in ("sin", "cos")}
    want = {c for c in X.columns if _numpy_bounded(X[c].to_numpy(), np.float32)}
    assert want and trig == want


def test_no_columns_gives_no_verdicts():
    """An empty column list returns an empty list without touching the frame."""
    assert bc.bounded_columns(pd.DataFrame({"a": [1.0]}), [], np.float32) == []
