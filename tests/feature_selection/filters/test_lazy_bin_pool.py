"""The bin pool of lazy engineered columns (``_lazy_bin_pool``): int8 codes streamed block by block with edges from the decision subsample, the subsample values held for row cuts, and the
discretisation reading the codes instead of the values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _lazy_bin_pool as P
from mlframe.feature_selection.filters import _lazy_engineered as L
from mlframe.feature_selection.filters._binning_spec import make_binning_spec
from mlframe.feature_selection.filters.discretization import categorize_dataset


def _base(n: int, seed: int = 0) -> pd.DataFrame:
    """Two float32 columns."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.standard_normal(n).astype(np.float32), "b": rng.exponential(size=n).astype(np.float32)})


def _pooled(base: pd.DataFrame, fn, sub_idx: np.ndarray, calls: "list[int] | None" = None) -> L.LazyEngineeredColumn:
    """A lazy column of ``fn(frame)`` with a block replay and its subsample values held."""

    def full() -> np.ndarray:
        """The full replay."""
        if calls is not None:
            calls.append(len(base))
        return np.asarray(fn(base), dtype=np.float32)

    def block(a: int, b: int) -> np.ndarray:
        """The replay of a row block."""
        if calls is not None:
            calls.append(b - a)
        return np.asarray(fn(base.iloc[a:b]), dtype=np.float32)

    sub = np.asarray(fn(base.iloc[sub_idx]), dtype=np.float32)
    return L.LazyEngineeredColumn(full, len(base), head_replay=lambda r: block(0, r), block_replay=block, sub_idx=sub_idx, sub_values=sub)


SPEC = make_binning_spec("quantile", "rice_capped", warn=False)
KEY = P.pool_spec_key(SPEC, None, "separate_bin")


def test_codes_equal_binning_the_values_with_the_same_edges_and_are_int8():
    """The pooled codes are ``searchsorted(edges, values, 'right')`` of the materialised values with the edges the pool chose; no full replay is run to make them."""
    L.release_caches()
    base = _base(20_000)
    sub_idx = np.sort(np.random.default_rng(1).choice(len(base), 3000, replace=False))
    calls: "list[int]" = []
    col = _pooled(base, lambda d: d["a"].to_numpy() * d["b"].to_numpy(), sub_idx, calls)
    edges, codes = col.bin_codes(KEY)
    assert codes.dtype == np.int8 and codes.shape == (len(base),)
    assert max(calls) <= P.BLOCK_ROWS and sum(calls) == len(base)
    values = np.asarray(col)
    assert np.array_equal(codes, np.searchsorted(edges, values.astype(np.float64), side="right"))
    assert edges.size + 1 == 48  # rice_capped at 20000 rows: min(cap 48, round(2 * 20000 ** (1/3)) = 54)


def test_block_streaming_equals_one_shot():
    """Codes streamed in blocks of 777 rows equal one block of every row."""
    base = _base(5000)
    vals = (base["a"] ** 2).to_numpy()
    edges = P.pool_edges(vals[:1000], len(base), KEY)
    assert edges is not None
    small = P.stream_codes(lambda a, b: vals[a:b], len(vals), edges, block_rows=777)
    one = P.stream_codes(lambda a, b: vals[a:b], len(vals), edges, block_rows=len(vals))
    assert small is not None and np.array_equal(small, one)


def test_a_non_finite_or_low_cardinality_column_is_declined():
    """A NaN in a block or a subsample of few distinct values leaves the column to the values path."""
    base = _base(4000)
    sub_idx = np.arange(0, 4000, 4)
    nan_col = _pooled(base, lambda d: np.where(d["a"].to_numpy() > 2.5, np.nan, d["a"].to_numpy()), sub_idx)
    low_col = _pooled(base, lambda d: np.round(d["b"].to_numpy()).clip(0, 3), sub_idx)
    before = L.STATS["pool_declined"]
    assert nan_col.bin_codes(KEY) is None and low_col.bin_codes(KEY) is None
    assert L.STATS["pool_declined"] - before == 2


def test_take_of_the_subsample_rows_is_answered_from_the_held_values():
    """A cut of the decision rows (or of a part of them) reads the held values: nothing is replayed; other rows still gather."""
    L.release_caches()
    base = _base(8000)
    sub_idx = np.sort(np.random.default_rng(2).choice(len(base), 1000, replace=False))
    calls: "list[int]" = []
    fn = lambda d: d["a"].to_numpy() - d["b"].to_numpy()
    col = _pooled(base, fn, sub_idx, calls)
    before = L.STATS["pool_take_hits"]
    expected = fn(base)
    assert np.array_equal(np.asarray(col.take(sub_idx)), expected[sub_idx].astype(np.float32))
    part = sub_idx[::3]
    assert np.array_equal(np.asarray(col.take(part)), expected[part].astype(np.float32))
    assert calls == [] and L.STATS["pool_take_hits"] - before == 2
    X = pd.concat([base, pd.DataFrame({"e": col}, index=base.index, copy=False)], axis=1)
    assert np.array_equal(X.iloc[sub_idx]["e"].to_numpy(), expected[sub_idx].astype(np.float32)) and calls == []
    other = np.array([sub_idx[0], np.setdiff1d(np.arange(len(base)), sub_idx)[0]])
    assert np.array_equal(np.asarray(col.take(other)), expected[other].astype(np.float32)) and calls


@pytest.mark.parametrize("pool", ["1", "0"])
def test_categorize_dataset_reads_the_pooled_codes(monkeypatch, pool):
    """With the pool the lazy columns' codes are the pooled ones (no full replay); without it they are binned from the values. The edges agree when the subsample is every row, so the matrices match."""
    L.release_caches()
    base = _base(6000)
    every = np.arange(len(base))
    lazies = {"p": _pooled(base, lambda d: d["a"].to_numpy() * 2.0 + 1.0, every), "q": _pooled(base, lambda d: np.sqrt(d["b"].to_numpy()), every)}
    X = pd.concat([base, pd.DataFrame(lazies, index=base.index, copy=False)], axis=1)
    monkeypatch.setenv("MLFRAME_FE_LAZY_BIN_POOL", pool)
    before = dict(L.STATS)
    data, cols, nbins = categorize_dataset(X, binning=SPEC, missing_strategy="separate_bin", dtype=np.int32)
    after = dict(L.STATS)
    monkeypatch.setenv("MLFRAME_FE_LAZY_BIN_POOL", "0")
    L.release_caches()
    ref, ref_cols, ref_nbins = categorize_dataset(X, binning=SPEC, missing_strategy="separate_bin", dtype=np.int32)
    assert cols == ref_cols and np.array_equal(data, ref) and np.array_equal(nbins, ref_nbins)
    if pool == "1":
        assert after["pool_columns"] - before["pool_columns"] == 2 and after["replayed"] == before["replayed"]


def test_the_pool_counters_track_bytes_and_the_value_cache_shrinks_by_them():
    """The codes and subsample bytes are counted while the column lives and taken off when it is collected; the value cache bound is lowered by them."""
    import gc

    L.release_caches()
    gc.collect()  # columns of earlier tests are collected now, not between the reads below
    base = _base(10_000)
    sub_idx = np.arange(0, 10_000, 5)
    start_codes, start_sub = L.STATS["pool_code_bytes"], L.STATS["pool_sub_bytes"]
    bound_before = L._CACHE.bound()
    col = _pooled(base, lambda d: d["a"].to_numpy(), sub_idx)
    col.bin_codes(KEY)
    assert L.STATS["pool_code_bytes"] - start_codes == 10_000 and L.STATS["pool_sub_bytes"] - start_sub == 2000 * 4
    assert col.pool_bytes() == 10_000 + 8000
    assert L._CACHE.bound() <= bound_before
    del col
    gc.collect()
    assert L.STATS["pool_code_bytes"] == start_codes and L.STATS["pool_sub_bytes"] == start_sub


def test_the_decision_seam_holds_the_subsample_and_streams_codes(monkeypatch):
    """Above the lazy floor the seam's winners carry the decision subsample; their pooled codes equal the codes of the eager values under the pooled edges."""
    from types import SimpleNamespace

    from mlframe.feature_selection.filters import engineered_recipes
    from mlframe.feature_selection.filters._mrmr_fit_impl._helpers import fe_decide_on_subsample

    def replay(recipe, X, **_kwargs):
        """``a * b``."""
        return np.asarray(X["a"], dtype=np.float64) * np.asarray(X["b"], dtype=np.float64)

    def family(X_sub, y_sub, **kwargs):
        """Appends ``a*b``."""
        out = X_sub.copy()
        out["a*b"] = replay(None, X_sub)
        return out, [SimpleNamespace(name="a*b")]

    monkeypatch.setattr(engineered_recipes, "apply_recipe", replay)
    monkeypatch.setenv("MLFRAME_FE_LAZY_REPLAY_MIN_ROWS", "1000")
    monkeypatch.setenv("MLFRAME_FE_LAZY_BIN_POOL", "1")
    base = _base(9000)
    out = fe_decide_on_subsample(family, base, np.zeros(len(base)), subsample_n=1500, recipes_at=1)[0]
    col = out["a*b"].array
    assert isinstance(col, L.LazyEngineeredColumn) and col._sub_values is not None and col._sub_values.shape == (1500,)
    edges, codes = col.bin_codes(KEY)
    full = replay(None, base).astype(np.float32)
    assert np.array_equal(codes, np.searchsorted(edges, full.astype(np.float64), side="right"))
    assert np.array_equal(col.take(col._sub_idx).to_numpy(), full[col._sub_idx])
