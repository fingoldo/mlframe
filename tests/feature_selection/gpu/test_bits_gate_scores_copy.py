"""The MI vector of the bit-set noise gate crosses the bus once, in the criterion dtype; the pair search and the family gate share that copy."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as B


def _setup(seed: int, n: int = 3000, k: int = 400, k_y: int = 3):
    """Labels, resident codes with one informative column, the label-permutation matrix and the bin counts."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k_y, n).astype(np.int64)
    codes = rng.integers(0, 8, size=(n, k)).astype(np.int8)
    codes[:, 0] = (y * 2 + rng.integers(0, 2, n)).astype(np.int8)
    codes[:, 1] = codes[:, 0]  # an identical partition: an exact tie
    perms = cp.asarray(np.stack([y] + [rng.permutation(y) for _ in range(20)]).astype(np.int32))
    return y, cp.asarray(codes), perms, np.full(k, 8, dtype=np.int64), k_y


def test_scores_cross_in_the_criterion_dtype(monkeypatch):
    """Relaxed (the default): half the bytes of a double per column, the values the float32 rounding of the double ones, exact ties kept. Strict: the double values themselves."""
    from mlframe.feature_selection.filters._gpu_strict_fe import residency_audit

    y, d_codes, perms, nbins, k_y = _setup(0)
    k = int(d_codes.shape[1])
    monkeypatch.setenv("MLFRAME_CRIT_DTYPE_RELAXED", "0")
    exact = B.bits_gate_mi(d_codes, nbins, perms, k_y, (0.99,))
    monkeypatch.setenv("MLFRAME_CRIT_DTYPE_RELAXED", "1")
    with residency_audit() as rep:
        relaxed = B.bits_gate_mi(d_codes, nbins, perms, k_y, (0.99,), B.labels_key(y))
    assert relaxed.dtype == np.float64
    np.testing.assert_array_equal(relaxed, exact.astype(np.float32).astype(np.float64))
    assert relaxed[0] == relaxed[1] > 0.0
    # the float32 vector and the packed mask, filed under the score-table tag; nothing else of size crosses
    assert sum(rep.tagged.get("noise_gate_scores_host", [])) <= 4 * k + k // 8 + 64, rep.tagged
    assert sum(rep.d2h) <= 64, rep.summary()


def test_the_family_gate_reads_the_same_rounded_copy():
    """The remembered ungated vector is the host copy the call made, rounded like the family gate's own observed values: no second copy, equal values."""
    from mlframe.feature_selection.filters._family_maxt_gate_device import _FamilyOnDevice

    y, d_codes, perms, nbins, k_y = _setup(1)
    B.bits_gate_mi(d_codes, nbins, perms, k_y, (0.99,), B.labels_key(y))
    kept = B.recall_observed(d_codes, B.labels_key(y))
    assert isinstance(kept, np.ndarray) and kept.dtype == np.float64
    fam = _FamilyOnDevice(cp, [d_codes], y, k_y)
    np.testing.assert_array_equal(kept, fam.observed())
