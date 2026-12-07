"""Device root-split verdict (one block per column, bit-packed deduplicated stream) equals ``root_decision_packed`` of the host for two seeds: exact int match."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._numba_utils_root_decision import (
    ACCEPTED,
    REJECTED,
    column_tie_runs,
    dedup_label_bits,
    pack_sorted_labels,
    root_decision_packed,
)
from mlframe.feature_selection.filters._numba_utils_root_decision_twin_gpu import root_decision_packed_dev

_MIN_SPLIT = 10
_ALPHA = 0.05
_ANALYTIC_MIN_N = 200
_ANALYTIC_MIN_CELL = 5.0


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _column(rng, kind, n):
    """A sorted column and its 0/1 labels: a strong step (root accepted), pure noise (rejected), or a weak step (either); some columns have tied values."""
    x = rng.uniform(0.0, 1.0, n)
    if kind % 3 == 0:
        x = np.round(x, 1)
    x = np.sort(x)
    if kind % 4 == 1:
        y = (rng.random(n) < 0.5).astype(np.int64)
    elif kind % 4 == 2:
        y = ((x > 0.4) ^ (rng.random(n) < 0.3)).astype(np.int64)
    else:
        y = ((x > 0.5) ^ (rng.random(n) < 0.05)).astype(np.int64)
    return x, y


def _host_stream(x, y):
    """The host packing of one column: returns (packed deduplicated bits, points, forbidden boundaries)."""
    n = y.shape[0]
    starts, ends = column_tie_runs(x)
    words = (n + 63) >> 6
    raw = np.zeros(words, dtype=np.uint64)
    pack_sorted_labels(y, np.arange(n, dtype=np.int64), raw)
    out = np.zeros(words, dtype=np.uint64)
    forb = np.zeros(max(1, starts.shape[0]), dtype=np.int64)
    m, nf = dedup_label_bits(raw, n, starts, ends, out, forb)
    return out, m, forb[:nf].copy()


def _batch(seed, n_cols=24):
    """``n_cols`` columns of varied size (some below the analytic gate), padded to one common width."""
    rng = np.random.default_rng(seed)
    streams = []
    for k in range(n_cols):
        n = int(rng.integers(30, 3000)) if k % 5 == 4 else int(rng.integers(400, 3000))
        x, y = _column(rng, k, n)
        streams.append(_host_stream(x, y))
    W = max(s[0].shape[0] for s in streams)
    F = max(1, max(s[2].shape[0] for s in streams))
    bits = np.zeros((n_cols, W), dtype=np.uint64)
    forb = np.zeros((n_cols, F), dtype=np.int64)
    m = np.empty(n_cols, dtype=np.int64)
    nf = np.empty(n_cols, dtype=np.int64)
    for k, (b, mk, fb) in enumerate(streams):
        bits[k, : b.shape[0]] = b
        forb[k, : fb.shape[0]] = fb
        m[k] = mk
        nf[k] = fb.shape[0]
    return bits, m, forb, nf


@pytest.mark.parametrize("seed", [0, 1])
def test_root_decision_device_matches_host_exactly(seed):
    """Device root-split verdicts match the host ``root_decision_packed`` exactly on a batch of 24 columns."""
    _needs_gpu()
    bits, m, forb, nf = _batch(seed)
    host = np.array(
        [root_decision_packed(bits[k], int(m[k]), forb[k], int(nf[k]), _MIN_SPLIT, _ALPHA, _ANALYTIC_MIN_N, _ANALYTIC_MIN_CELL) for k in range(bits.shape[0])],
        dtype=np.int32,
    )
    dev = root_decision_packed_dev(bits, m, forb, nf, _MIN_SPLIT, _ALPHA, _ANALYTIC_MIN_N, _ANALYTIC_MIN_CELL)
    assert dev is not None
    mismatches = int(np.count_nonzero(dev != host))
    print(f"[root_decision_packed seed={seed}] columns={host.shape[0]} accepted={int(np.sum(host == ACCEPTED))} "
          f"rejected={int(np.sum(host == REJECTED))} mismatches={mismatches} (int verdict, exact match required)")
    assert host.shape[0] > 0 and np.any(host == ACCEPTED) and np.any(host == REJECTED)
    np.testing.assert_array_equal(dev, host)
