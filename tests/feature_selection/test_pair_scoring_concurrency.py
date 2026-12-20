"""Concurrent pair scoring (``MLFRAME_FE_PAIR_WORKERS``) must return exactly what the serial pair loop returns.

The result dict, the rejection ledger (content and order), the emitted columns and the external-validation draws (which break ties among leaders)
are compared between the serial run and runs with 2 and 4 workers, over several seeds, on small CPU-only data. One test forces the chunked
cross-pair path with at least three chunks, so the chunk barrier of the double-buffer pipeline is exercised.
"""

from __future__ import annotations

import itertools
import threading
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters._feature_engineering_pairs import _pairs_concurrent, _pairs_core, _pairs_core_parts


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch):
    """CPU kernels only: the comparison must not depend on a device."""
    monkeypatch.setenv("MLFRAME_DISABLE_GPU", "1")


def _inputs(seed: int, n: int = 3000, n_feat: int = 6, extval_seed: "int | None" = None) -> dict:
    """A small pair search: every pair of ``n_feat`` features, a target built from products so several pairs are admitted and reach the
    external validation, which draws ``fe_max_external_validation_factors`` of the remaining features."""
    from mlframe.feature_selection.filters.discretization import discretize_array
    from mlframe.feature_selection.filters.feature_engineering import create_binary_transformations, create_unary_transformations
    from mlframe.feature_selection.filters.info_theory import merge_vars

    rng = np.random.default_rng(seed)
    cols = [f"f{i}" for i in range(n_feat)]
    df = pd.DataFrame({c: rng.uniform(0.5, 3.0, n) for c in cols}).astype(np.float32)
    v = df.to_numpy()
    y_cont = v[:, 0] * v[:, 1] + np.log(v[:, 2]) * v[:, 3] + 0.3 * rng.normal(size=n)
    nb = 6
    data = np.column_stack([discretize_array(df[c].to_numpy(), n_bins=nb, method="quantile", dtype=np.int32) for c in cols])
    target = discretize_array(y_cont.astype(np.float32), n_bins=nb, method="quantile", dtype=np.int32)
    data = np.column_stack([data, target])
    classes_y, freqs_y, _ = merge_vars(
        factors_data=data,
        vars_indices=np.array([n_feat], dtype=np.int64),
        var_is_nominal=None,
        factors_nbins=np.array([nb] * (n_feat + 1), dtype=np.int64),
        dtype=np.int32,
    )
    pairs = {((i, j), 0.05 + 0.01 * k): 1.0 + 0.1 * k for k, (i, j) in enumerate(itertools.combinations(range(n_feat), 2))}
    return dict(
        prospective_pairs=pairs,
        X=df,
        unary_transformations=create_unary_transformations(preset="minimal"),
        binary_transformations=create_binary_transformations(preset="minimal"),
        classes_y=classes_y,
        classes_y_safe=classes_y.copy(),
        freqs_y=freqs_y,
        num_fs_steps=0,
        cols=cols,
        original_cols={i: i for i in range(n_feat)},
        fe_max_steps=1,
        fe_npermutations=3,
        fe_max_pair_features=2,
        fe_print_best_mis_only=True,
        fe_min_nonzero_confidence=0.0,
        fe_min_engineered_mi_prevalence=0.0,
        fe_good_to_best_feature_mi_threshold=0.0,  # every scored configuration is a leader: the tie-break by external validation always runs
        fe_max_external_validation_factors=2,  # fewer than the 4 external features: the subset is drawn from the RNG
        numeric_vars_to_consider=list(range(n_feat)),
        quantization_nbins=nb,
        quantization_method="quantile",
        quantization_dtype=np.int32,
        times_spent=defaultdict(float),
        verbose=0,
        subsample_seed=seed if extval_seed is None else extval_seed,  # no subsample at this n: the seed only feeds the external-validation RNG
        usability_y_continuous=y_cont.astype(np.float64),
    )


def _run(monkeypatch, seed: int, workers: int) -> tuple:
    """One pair search with ``workers`` pair threads; returns (result dict, rejection ledger)."""
    monkeypatch.setenv(_pairs_concurrent.PAIR_WORKERS_ENV, str(workers))
    ledger: list = []
    res = _pairs_core.check_prospective_fe_pairs(**_inputs(seed), rejection_ledger_out=ledger)
    return res, ledger


def _assert_same(a, b, path="res"):
    """Recursive equality that treats NaN as equal and compares arrays element-wise, dict keys in order."""
    if isinstance(a, dict):
        assert isinstance(b, dict), path
        assert list(a.keys()) == list(b.keys()), f"{path}: keys or their order differ"
        for k in a:
            _assert_same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, (set, frozenset)):
        assert a == b, path
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.shape == b.shape and a.dtype == b.dtype, path
        assert np.array_equal(a, b, equal_nan=a.dtype.kind in "fc"), f"{path}: array values differ"
    elif isinstance(a, (float, np.floating)):
        assert (np.isnan(a) and np.isnan(b)) or a == b, f"{path}: {a!r} != {b!r}"
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def _emitted(res: dict) -> list:
    """The engineered feature names of every admitted pair, in result order."""
    return [name for key, entry in res.items() if isinstance(key, tuple) and len(key) == 2 and isinstance(entry, tuple) for name in entry[2]]


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_concurrent_pairs_equal_the_serial_loop(monkeypatch, seed):
    """2 and 4 workers: same result dict, same ledger in the same order, same emitted columns."""
    serial, serial_ledger = _run(monkeypatch, seed, 1)
    assert _emitted(serial), "no pair was admitted; the comparison lost its subject"
    for workers in (2, 4):
        res, ledger = _run(monkeypatch, seed, workers)
        _assert_same(serial, res)
        _assert_same(serial_ledger, ledger, "ledger")
        assert _emitted(res) == _emitted(serial)


def test_external_validation_draws_happen_in_pair_order(monkeypatch):
    """The tie-break RNG is drawn by several pairs, and the concurrent path admits the draws in pair order (so the results above can match)."""
    order: list = []
    lock = threading.Lock()
    real_choice = _pairs_concurrent.OrderedRng.choice

    def _recording_choice(self, *args, **kwargs):
        """Record which pair drew, in draw order."""
        out = real_choice(self, *args, **kwargs)
        with lock:
            order.append(self._k)
        return out

    monkeypatch.setattr(_pairs_concurrent.OrderedRng, "choice", _recording_choice)
    serial, _ = _run(monkeypatch, 3, 1)
    res, _ = _run(monkeypatch, 3, 4)
    assert len(order) >= 2, "fewer than two pairs drew the external-validation RNG; the tie-break was not exercised"
    assert order == sorted(order), f"draws out of pair order: {order}"
    _assert_same(serial, res)


def _differs(a, b) -> bool:
    """True when ``_assert_same`` finds the two results different."""
    try:
        _assert_same(a, b)
    except AssertionError:
        return True
    return False


def test_the_rng_draw_decides_the_tie_break(monkeypatch):
    """Guard on the fixture: a different external-validation stream changes some result, so an unordered draw would be caught by the tests above."""
    monkeypatch.setenv(_pairs_concurrent.PAIR_WORKERS_ENV, "1")
    base = _pairs_core.check_prospective_fe_pairs(**_inputs(3))
    changed = 0
    for extval_seed in (11, 12345, 99):
        other = _pairs_core.check_prospective_fe_pairs(**_inputs(3, extval_seed=extval_seed))
        changed += _differs(base, other)
    assert changed, "no external-validation seed changed the result; the fixture does not exercise the tie-break"


def test_chunk_boundaries_with_three_or_more_chunks(monkeypatch):
    """The cross-pair chunk path with a chunk width of two pairs: the main thread loads each chunk and every pair of it finishes before the next."""
    real = _pairs_core_parts._check_prospective__ignored_thread_multiplication_byte

    def _two_pairs_per_chunk(max_n_combs, X, n_binary, n_workers, verbose, chunk_max_cols, shared):
        """The real sizing, with the chunk capped at two pairs' worth of columns."""
        cols, buf = real(max_n_combs, X, n_binary, n_workers, verbose, chunk_max_cols, shared)
        return min(cols, 2 * max_n_combs * n_binary), buf

    monkeypatch.setattr(_pairs_core_parts, "_check_prospective__ignored_thread_multiplication_byte", _two_pairs_per_chunk)
    # the chunk path needs the hoisted shared buffer, which the real sizing grants only with enough free RAM; a busy or small runner declines it
    from mlframe.feature_selection.filters import _feature_engineering_mem_budget as _mem_budget

    monkeypatch.setattr(_mem_budget, "_available_ram_bytes_cached", lambda: 16 * 1024**3)
    loads: list = []
    real_preload = _pairs_concurrent._preload_chunk

    def _counting_preload(pair, common, serial_main_thread):
        """Count the chunk loads of the concurrent path and check no worker is mid-chunk."""
        real_preload(pair, common, serial_main_thread)
        loads.append(common["chunk_state"]["loaded_idx"])

    monkeypatch.setattr(_pairs_concurrent, "_preload_chunk", _counting_preload)
    for seed in (0, 5):
        loads.clear()
        serial, serial_ledger = _run(monkeypatch, seed, 1)
        for workers in (2, 4):
            loads.clear()
            res, ledger = _run(monkeypatch, seed, workers)
            assert len(loads) >= 3, f"only {len(loads)} chunks were loaded; the chunk barrier was not exercised"
            assert loads == sorted(loads), f"chunks loaded out of plan order: {loads}"
            _assert_same(serial, res)
            _assert_same(serial_ledger, ledger, "ledger")


def test_ticket_orders_draws_and_survives_abort():
    """Unit check of the ordered ticket: pair 1 waits for pair 0, a pair that never draws releases its successors, and abort frees waiters."""
    ticket = _pairs_concurrent.PairDrawTicket()
    rng = np.random.default_rng(0)
    seen: list = []

    def _draw(k):
        """Draw once as pair ``k`` and record the draw order."""
        r = _pairs_concurrent.OrderedRng(rng, ticket, k)
        r.choice(10, 2, replace=False)
        seen.append(k)

    t2 = threading.Thread(target=_draw, args=(2,))
    t2.start()
    t2.join(0.2)
    assert t2.is_alive(), "pair 2 drew before pairs 0 and 1"
    _draw(0)
    ticket.resolve(1)  # pair 1 finished without drawing
    t2.join(5.0)
    assert seen == [0, 2]

    ticket2 = _pairs_concurrent.PairDrawTicket()
    t = threading.Thread(target=ticket2.wait_turn, args=(3,))
    t.start()
    ticket2.abort()
    t.join(5.0)
    assert not t.is_alive(), "abort did not release a waiting pair"


def test_unset_env_keeps_the_serial_loop_on_a_large_frame(monkeypatch):
    """Default (no env) on a frame above the auto size: the concurrent path is never entered."""
    monkeypatch.delenv(_pairs_concurrent.PAIR_WORKERS_ENV, raising=False)
    monkeypatch.setattr(_pairs_concurrent, "_AUTO_MAX_CELLS", 0)
    assert _pairs_concurrent.requested_pair_workers(500, 10) == 1
    assert _pairs_concurrent.requested_pair_workers() == 1
    called: list = []
    monkeypatch.setattr(_pairs_core, "score_pairs_concurrently", lambda **kw: called.append(1))
    _pairs_core.check_prospective_fe_pairs(**_inputs(0, n=500))
    assert not called


def test_auto_worker_rule_on_a_small_frame(monkeypatch):
    """The auto rule (when a default is configured): the auto count on a small frame of a host with enough cores, one otherwise; an explicit value wins. The shipped default is one worker."""
    assert _pairs_concurrent._AUTO_WORKERS == 1
    monkeypatch.delenv(_pairs_concurrent.PAIR_WORKERS_ENV, raising=False)
    monkeypatch.setattr(_pairs_concurrent, "_AUTO_WORKERS", 3)  # the shipped default is 1 (see the constant's note); the rule itself is pinned here
    monkeypatch.setattr(_pairs_concurrent.os, "cpu_count", lambda: 8)
    assert _pairs_concurrent.requested_pair_workers(100_000, 100) == 3
    assert _pairs_concurrent.requested_pair_workers(500_000, 1000) == 1
    monkeypatch.setattr(_pairs_concurrent.os, "cpu_count", lambda: 4)
    assert _pairs_concurrent.requested_pair_workers(100_000, 100) == 1
    monkeypatch.setenv(_pairs_concurrent.PAIR_WORKERS_ENV, "2")
    assert _pairs_concurrent.requested_pair_workers(500_000, 1000) == 2
