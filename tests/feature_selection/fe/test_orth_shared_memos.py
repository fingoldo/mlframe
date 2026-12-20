"""Work the hybrid orthogonal variants share inside one fit: quantile codes per column (jmim, cmim, tc), per-column scorer values (dCor of the gate and the ensemble), the raw MI baseline,
meta's correlation matrix and the in-flight guard of the basis pool. Every shared value equals the unshared one; ``MLFRAME_ORTH_SHARED_MEMO=0`` computes as if alone.
"""

import threading
import time

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _orthogonal_univariate_fe as U
from mlframe.feature_selection.filters._orthogonal_cmim_fe import _shared_quantile_codes
from mlframe.feature_selection.filters._orthogonal_jmim_fe import _batched_code_columns
from mlframe.feature_selection.filters._orthogonal_univariate_fe import _orth_scoring_memo as M


def _wait_until(condition, timeout=30.0):
    """Block until ``condition()`` holds, polling a clock-free event with a short timeout; fail after ``timeout`` seconds."""
    tick = threading.Event()
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "the condition never held"
        tick.wait(0.002)


def _matrix(n=3000, p=8, seed=0):
    """Continuous columns with a few ties."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    X[:, 2] = np.round(X[:, 2], 1)
    return X


def test_quantile_codes_are_shared_between_binners_and_equal_to_computing_them_alone():
    """jmim's batched binner and cmim's column binner give the same codes, so the second caller computes nothing; outside a scope nothing is kept."""
    X = _matrix()
    alone_batched = _batched_code_columns(X, 10)
    alone_blocked = _shared_quantile_codes(X, 10)  # no scope: computed
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(alone_batched, alone_blocked))
    calls = []

    def counting(a):
        """Count the columns binned."""
        calls.append(a.shape[1])
        return _batched_code_columns(a, 10)

    with M.orth_scoring_memo_scope():
        first = M.cached_quantile_codes(X, nbins=10, method="quantile", compute=counting)
        second = _shared_quantile_codes(X, 10)
        again = M.cached_quantile_codes(X, nbins=10, method="quantile", compute=counting)
    assert calls == [X.shape[1]], "the second and third caller must hit the memo"
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(first, second)) and all(np.array_equal(a, b) for a, b in zip(first, again))
    assert not first[0].flags.writeable


def test_a_partly_known_matrix_bins_only_the_new_columns():
    """Columns already in the memo are not binned again; the misses go in one call."""
    X = _matrix()
    seen = []

    def counting(a):
        """Record the columns handed to the binner."""
        seen.append(a.shape[1])
        return _batched_code_columns(a, 10)

    with M.orth_scoring_memo_scope():
        M.cached_quantile_codes(X[:, :5], nbins=10, method="quantile", compute=counting)
        out = M.cached_quantile_codes(X, nbins=10, method="quantile", compute=counting)
    assert seen == [5, 3] and len(out) == X.shape[1]


def test_the_switch_turns_every_shared_memo_off(monkeypatch):
    """With ``MLFRAME_ORTH_SHARED_MEMO=0`` the codes are computed on every call even inside a scope."""
    monkeypatch.setenv("MLFRAME_ORTH_SHARED_MEMO", "0")
    X = _matrix()
    calls = []
    with M.orth_scoring_memo_scope():
        for _ in range(2):
            M.cached_quantile_codes(X, nbins=10, method="quantile", compute=lambda a: calls.append(1) or _batched_code_columns(a, 10))
    assert len(calls) == 2


def test_column_values_are_remembered_per_column_and_equal_the_batch():
    """A scorer whose value of a column does not depend on its batch is computed once per column; a subset of known columns costs nothing."""
    X = _matrix(p=6)
    y = (X[:, 0] > 0).astype(np.int64)
    calls = []

    def batch(m):
        """A deterministic per-column score, counted."""
        calls.append(m.shape[1])
        return np.abs(np.corrcoef(m.T, y)[-1, :-1])

    with M.orth_scoring_memo_scope():
        full = M.cached_column_values(X, y, scorer="s", params=(1,), batch=batch)
        sub = M.cached_column_values(X[:, [4, 1]], y, scorer="s", params=(1,), batch=batch)
        other = M.cached_column_values(X, y, scorer="s", params=(2,), batch=batch)  # other hyper-parameters: its own entries
    assert calls == [6, 6]
    assert np.array_equal(full, batch(X)) and np.array_equal(sub, full[[4, 1]]) and np.array_equal(other, full)


def test_the_shared_raw_mi_baseline_equals_the_plain_batch(monkeypatch):
    """Inside a scope the baseline comes from the per-column memo; the values equal the plain batch and the off switch gives the plain batch too."""
    from mlframe.feature_selection.filters._orthogonal_univariate_fe._orth_mi_backends import _mi_classif_batch

    X = _matrix()
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    cols = [f"c{i}" for i in range(X.shape[1])]
    plain = dict(zip(cols, _mi_classif_batch(X, y, nbins=10).tolist()))
    with M.orth_scoring_memo_scope():
        shared = M.shared_raw_mi_baseline(cols, X, y, nbins=10)
        again = M.shared_raw_mi_baseline(cols, X, y, nbins=10)
    assert shared == pytest.approx(plain) and again == shared
    monkeypatch.setenv("MLFRAME_ORTH_SHARED_MEMO", "0")
    assert M.shared_raw_mi_baseline(cols, X, y, nbins=10) == pytest.approx(plain)


def test_meta_correlation_matrix_comes_from_the_shared_build_inside_a_scope():
    """On all-finite columns the shared matrix gives the same maximum off-diagonal |corr| as meta's own build."""
    from mlframe.feature_selection.filters._orthogonal_meta_scorer_fe import _inter_x_max_corr

    rng = np.random.default_rng(3)
    base = rng.standard_normal(2000)
    df = pd.DataFrame({"a": base, "b": base * 0.9 + 0.1 * rng.standard_normal(2000), "c": rng.standard_normal(2000), "d": rng.standard_normal(2000)})
    alone = _inter_x_max_corr(df)
    with M.orth_scoring_memo_scope():
        shared = _inter_x_max_corr(df)
    assert shared == pytest.approx(alone, abs=1e-9) and alone > 0.9


def test_concurrent_lanes_build_the_basis_pool_once(monkeypatch):
    """Several threads asking for the same expansion at once: one build, the others wait and read the memo; every caller gets equal frames."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.standard_normal((600, 4)), columns=list("abcd"))
    builds = []
    real = U._generate_univariate_basis_features_impl
    release = threading.Event()

    def slow(*a, **k):
        """The real build, held until every lane is queued on the guard, counted."""
        builds.append(threading.get_ident())
        assert release.wait(30.0)
        return real(*a, **k)

    monkeypatch.setattr(U, "_generate_univariate_basis_features_impl", slow)
    monkeypatch.setattr(U, "_BASIS_INFLIGHT", {})
    U._BASIS_MEMO.clear()
    results = []

    def ask():
        """One lane's request."""
        results.append(U.generate_univariate_basis_features(X, degrees=(2, 3), basis="hermite"))

    threads = [threading.Thread(target=ask) for _ in range(4)]
    [t.start() for t in threads]
    _wait_until(lambda: any(entry[1] == 4 for entry in list(U._BASIS_INFLIGHT.values())))  # the builder holds the key and the other three wait on it
    release.set()
    [t.join() for t in threads]
    assert len(builds) == 1, f"the pool was built {len(builds)} times"
    assert len(results) == 4 and all(r.equals(results[0]) for r in results)
    assert U._BASIS_INFLIGHT == {}, "the in-flight table keeps an entry after every lane has left"


def test_the_guard_does_not_serialise_different_requests(monkeypatch):
    """Different keys build concurrently (the lock is per key)."""
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.standard_normal((400, 3)), columns=list("abc"))
    live, peak = [0], [0]
    lock = threading.Lock()
    real = U._generate_univariate_basis_features_impl
    both_building = threading.Barrier(2, timeout=30.0)  # passes only when the two builds are inside at the same time; a serialising guard breaks it

    def slow(*a, **k):
        """Track concurrent builds."""
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        try:
            both_building.wait()
            return real(*a, **k)
        finally:
            with lock:
                live[0] -= 1

    monkeypatch.setattr(U, "_generate_univariate_basis_features_impl", slow)
    U._BASIS_MEMO.clear()
    threads = [threading.Thread(target=lambda d=d: U.generate_univariate_basis_features(X, degrees=d, basis="hermite")) for d in ((2,), (3,))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert peak[0] == 2
