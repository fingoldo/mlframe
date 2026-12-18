"""The faster pieces of the weighted MDLP edge search give the old results bit for bit.

Covered: the local Mersenne Twister shuffles with numba's stream; the table permutation null (serial and spread over threads) gives the gains of the log-calling null; the counting sort of the null atoms
gives the mergesort order; the streaming root test never rejects a column the full search cuts; the per-column search with the parallel null gives the serial cuts; the edge workers' block reader
returns the columns of a row-major matrix and ``per_feature_edges`` gives the same edges for it as for a column-major copy.
"""

from __future__ import annotations

import numpy as np
import pytest

numba = pytest.importorskip("numba")

from mlframe.feature_selection.filters import _adaptive_nbins as an
from mlframe.feature_selection.filters import _adaptive_nbins_columns as anc
from mlframe.feature_selection.filters._mdlp_weighted_groups import (
    _null_atoms,
    _unit_permutation_null_njit,
    _unit_permutation_null_tab_njit,
    _unit_permutation_null_tab_par_njit,
    log_table,
)
from mlframe.feature_selection.filters._numba_utils_mt19937 import MT_N, mt_seed, mt_shuffle_range
from mlframe.feature_selection.filters._numba_utils_mdlp_weighted import (
    _null_atoms_njit,
    _weighted_cells,
    mdlp_weighted_cuts_presorted,
    mdlp_weighted_cuts_presorted_tab,
    mdlp_weighted_root_rejects_tab,
)


@numba.njit
def _numba_stream(a, lo, hi, b, seed):
    """Fisher-Yates over ``a[lo:hi]``, then over the whole of ``b`` (the stream continued), with numba's own generator."""
    np.random.seed(seed)
    for i in range(hi - 1, lo, -1):
        j = lo + np.random.randint(0, i - lo + 1)
        t = a[i]
        a[i] = a[j]
        a[j] = t
    for i in range(b.shape[0] - 1, 0, -1):
        j = np.random.randint(0, i + 1)
        t = b[i]
        b[i] = b[j]
        b[j] = t


@numba.njit
def _local_stream(a, lo, hi, b, seed):
    """The same shuffles from the local generator."""
    mt = np.empty(MT_N, np.int64)
    idx = mt_seed(mt, seed)
    idx = mt_shuffle_range(a, lo, hi, mt, idx)
    mt_shuffle_range(b, 0, b.shape[0], mt, idx)


@pytest.mark.parametrize("seed", [0, 1, 7919, 123456789, 2**32 - 1, 2**32 + 5])
@pytest.mark.parametrize("n,lo", [(2, 0), (3, 0), (17, 3), (1000, 10), (25000, 0)])
def test_local_generator_draws_numbas_stream(seed, n, lo):
    """The shuffle and the one continuing its stream match ``np.random.seed`` / ``np.random.randint`` inside numba (seeds past 32 bits wrap the same way)."""
    a, tail_a = np.arange(n, dtype=np.int64), np.arange(700, dtype=np.int64)
    b, tail_b = a.copy(), tail_a.copy()
    _numba_stream(a, lo, n, tail_a, seed)
    _local_stream(b, lo, n, tail_b, seed)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(tail_a, tail_b)


def _sorted_pair(rng, n, k, signal, ties):
    """A column sorted by value with its ``k``-class labels, ``ties`` rounding it to few distinct values."""
    x = rng.standard_normal(n).astype(np.float32)
    if ties:
        x = np.round(x * ties).astype(np.float32)
    y = np.clip(np.floor((signal * x + rng.standard_normal(n)) * k / 4 + k / 2), 0, k - 1).astype(np.int64)
    o = np.argsort(x, kind="stable")
    return np.ascontiguousarray(x[o], dtype=np.float64), np.ascontiguousarray(y[o])


@pytest.mark.parametrize("k,ties", [(2, 0), (3, 0), (2, 3), (5, 20)])
def test_table_nulls_give_the_log_null_gains(k, ties):
    """The table null, serial and parallel, returns the gains of ``_unit_permutation_null_njit`` for one-atom cells and for tied cells."""
    rng = np.random.default_rng(k * 10 + ties)
    xs, ys = _sorted_pair(rng, 6000, k, 0.5, ties)
    _, counts = _weighted_cells(xs, ys, int(ys.max()) + 1)
    tab = log_table(6000)
    for s0, e0 in [(0, counts.shape[0]), (0, max(2, counts.shape[0] // 3))]:
        cc = np.ascontiguousarray(counts[s0:e0])
        kk = cc.shape[1]
        atoms = _null_atoms_njit(cc)
        ref = _unit_permutation_null_njit(*atoms, cc.shape[0], kk, 5, 15, 11)
        np.testing.assert_array_equal(_unit_permutation_null_tab_njit(*atoms, cc.shape[0], kk, 5, 15, 11, tab), ref)
        np.testing.assert_array_equal(_unit_permutation_null_tab_par_njit(*atoms, cc.shape[0], kk, 5, 15, 11, tab), ref)


@pytest.mark.parametrize("mode", range(4))
def test_counting_sort_atoms_match_the_reference(mode):
    """``_null_atoms_njit`` (counting sort by size, or the build order when every atom is one row) returns what the Python ``_null_atoms`` does, sizes up to 100000 included."""
    rng = np.random.default_rng(mode)
    for _ in range(40):
        nc, k = int(rng.integers(1, 300)), int(rng.integers(2, 6))
        one_hot = np.eye(k, dtype=np.int64)[rng.integers(0, k, nc)]
        cc = [one_hot, rng.integers(0, 4, (nc, k)).astype(np.int64), one_hot * rng.integers(1, 50, (nc, 1)), one_hot * rng.integers(1, 100000, (nc, 1))][mode]
        cc = np.ascontiguousarray(cc[cc.sum(1) > 0])
        if cc.shape[0] == 0:
            continue
        for got, want in zip(_null_atoms_njit(cc), _null_atoms(cc)):
            np.testing.assert_array_equal(got, want)


def test_streaming_root_never_drops_a_cut():
    """Wherever the streaming root test rejects, the full search returns no cut (sizes from 40 to 30000, 2 to 16 classes, ties, depth 0, a large minimum split); noise columns are rejected."""
    rng = np.random.default_rng(3)
    rejected = 0
    for n in (40, 300, 5000, 30000):
        tab = log_table(n)
        for trial in range(24):
            k = [2, 3, 5, 16][trial % 4]
            xs, ys = _sorted_pair(rng, n, k, [0.0, 0.05, 0.3, 1.0][(trial // 4) % 4], [0, 2, 20][trial % 3])
            kk = int(ys.max()) + 1
            for mss, md in ((5, 8), (5, 0), (50, 3)):
                full = mdlp_weighted_cuts_presorted_tab(xs, ys, kk, mss, md, 0.05, 15, 0, 25000, 5.0, tab, False)
                rejects = mdlp_weighted_root_rejects_tab(xs, ys.astype(np.int8), kk, mss, md, 0.05, 25000, 5.0, tab)
                assert not (rejects and full.size), (n, trial, mss, md)
                rejected += int(rejects)
    assert rejected > 0
    noise_x, noise_y = _sorted_pair(np.random.default_rng(9), 30000, 2, 0.0, 0)
    assert mdlp_weighted_root_rejects_tab(noise_x, noise_y, 2, 5, 8, 0.05, 25000, 5.0, log_table(30000))


def test_parallel_null_search_gives_the_serial_cuts():
    """The per-column search with ``par_null`` (nodes of 2048 atoms and more spread their permutations over threads) returns the cuts of the serial search and of the untabled kernel."""
    rng = np.random.default_rng(4)
    tab = log_table(40000)
    for k in (2, 3):
        xs, ys = _sorted_pair(rng, 40000, k, 1.0, 0)
        kk = int(ys.max()) + 1
        args = (xs, ys, kk, 5, 8, 0.05, 15, 0, 25000, 5.0)
        serial = mdlp_weighted_cuts_presorted_tab(*args, tab, False)
        assert serial.size > 0
        np.testing.assert_array_equal(mdlp_weighted_cuts_presorted_tab(*args, tab, True), serial)
        np.testing.assert_array_equal(mdlp_weighted_cuts_presorted(*args), serial)


def test_block_reader_reads_row_major_columns():
    """The edge workers' block reader gives each column of a row-major float32 matrix as a contiguous double vector; other layouts read column by column."""
    rng = np.random.default_rng(6)
    X = rng.standard_normal((500, 40), dtype=np.float32)
    read = an._column_block_reader(X, lambda j: X[:, j].astype(np.float64))
    block = [3, 4, 5, 20, 39]
    for j, col in zip(block, read(block)):
        assert col.dtype == np.float64 and col.flags.c_contiguous
        np.testing.assert_array_equal(col, X[:, j].astype(np.float64))
    calls = []
    XF = np.asfortranarray(X)
    read_f = an._column_block_reader(XF, lambda j: calls.append(j) or XF[:, j].astype(np.float64))
    read_f([1, 2])
    assert calls == [1, 2]


def test_per_feature_edges_same_for_row_and_column_major():
    """MDLP edges of a row-major frame (read in blocks by the workers) equal those of its column-major copy, column by column, with signal and noise columns."""
    rng = np.random.default_rng(7)
    n = 6000
    X = rng.standard_normal((n, 40), dtype=np.float32)
    y = (X[:, 0] + 0.5 * X[:, 1] + rng.standard_normal(n) > 0).astype(np.int8)
    anc.clear_edge_memo()
    row_major = an.per_feature_edges(X, y=y, method="mdlp", n_jobs=4)
    anc.clear_edge_memo()
    col_major = an.per_feature_edges(np.asfortranarray(X), y=y, method="mdlp", n_jobs=4)
    assert len(row_major) == len(col_major) == 40
    for a, b in zip(row_major, col_major):
        np.testing.assert_array_equal(a, b)
    assert row_major[0].size > 0
