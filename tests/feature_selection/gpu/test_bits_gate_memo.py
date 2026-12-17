"""A candidate chunk gated again (a later FE step builds the same pair, or an equivalent formula gives the same codes) reads the stored gate result instead of running the gate."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as B
from mlframe.feature_selection.filters._resident_content_key import device_content_key


def _setup(seed: int, n: int = 3000, k: int = 300, k_y: int = 3):
    """Labels, resident codes with one informative column, the label-permutation matrix and the bin counts."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, k_y, n).astype(np.int64)
    codes = rng.integers(0, 8, size=(n, k)).astype(np.int8)
    codes[:, 0] = (y * 2 + rng.integers(0, 2, n)).astype(np.int8)
    perms = cp.asarray(np.stack([y] + [rng.permutation(y) for _ in range(20)]).astype(np.int32))
    return y, codes, perms, np.full(k, 8, dtype=np.int64), k_y


@pytest.mark.parametrize("shape, dtype", [((3000, 300), np.int8), ((7, 3), np.uint8), ((6, 3), np.int16), ((1000, 17), np.int64)])
def test_content_key_follows_the_content_not_the_object(shape, dtype):
    """Equal content in two device arrays gives one key (every word width: 8-, 4- and 1-byte reads); one changed element, another shape or another dtype gives another."""
    rng = np.random.default_rng(3)
    host = rng.integers(0, 100, size=shape).astype(dtype)
    a, b = cp.asarray(host), cp.asarray(host.copy())
    assert device_content_key(cp, a) == device_content_key(cp, b)
    host2 = host.copy()
    host2.flat[host2.size // 2] += 1
    assert device_content_key(cp, cp.asarray(host2)) != device_content_key(cp, a)
    assert device_content_key(cp, a.reshape(-1)) != device_content_key(cp, a)
    other = np.int32 if np.dtype(dtype) != np.dtype(np.int32) else np.int64
    assert device_content_key(cp, cp.asarray(host.astype(other))) != device_content_key(cp, a)


def test_a_view_with_gaps_has_no_key():
    """A column slice of a wider matrix is not contiguous: no key, so no memo entry (the gate runs as before)."""
    a = cp.zeros((100, 10), dtype=cp.int8)
    assert device_content_key(cp, a[:, :4]) is None


def test_a_repeated_chunk_reads_the_stored_result(monkeypatch):
    """The second call with an equal chunk in another device array returns the same vector, keeps the observed MI for the family gate under the new array, and launches no gate kernel."""
    with B.gate_memo_scope():
        import mlframe.feature_selection.filters._family_maxt_cuda_bits as FB

        B._GATE_MEMO.clear()
        y, codes, perms, nbins, k_y = _setup(0)
        key = B.labels_key(y)
        first_codes = cp.asarray(codes)
        first = B.bits_gate_mi(first_codes, nbins, perms, k_y, (0.99,), key)
        first_observed = B.recall_observed(first_codes, key).copy()
        launches = []
        real = FB.launch_family_null
        monkeypatch.setattr(FB, "launch_family_null", lambda *a, **k: (launches.append(1), real(*a, **k))[1])
        again_codes = cp.asarray(codes.copy())
        again = B.bits_gate_mi(again_codes, nbins, perms, k_y, (0.99,), key)
        assert launches == []  # the stored result was read
        np.testing.assert_array_equal(again, first)
        np.testing.assert_array_equal(B.recall_observed(again_codes, key), first_observed)
        again[0] = -1.0  # the caller owns its copy: the stored vector is untouched
        np.testing.assert_array_equal(B.bits_gate_mi(cp.asarray(codes.copy()), nbins, perms, k_y, (0.99,), key), first)


def test_another_confidence_or_target_runs_the_gate(monkeypatch):
    """A different confidence or other shuffled targets is another result: the gate runs and the value equals a fresh computation."""
    with B.gate_memo_scope():
        import mlframe.feature_selection.filters._family_maxt_cuda_bits as FB

        B._GATE_MEMO.clear()
        _y, codes, perms, nbins, k_y = _setup(1)
        d_codes = cp.asarray(codes)
        B.bits_gate_mi(d_codes, nbins, perms, k_y, (0.99,))
        launches = []
        real = FB.launch_family_null
        monkeypatch.setattr(FB, "launch_family_null", lambda *a, **k: (launches.append(1), real(*a, **k))[1])
        other_conf = B.bits_gate_mi(d_codes, nbins, perms, k_y, (0.5,))
        assert launches
        launches.clear()
        other_perms = perms.copy()
        other_perms[1:] = other_perms[1:, ::-1]
        other_target = B.bits_gate_mi(d_codes, nbins, other_perms, k_y, (0.99,))
        assert launches
        B._GATE_MEMO.clear()
        np.testing.assert_array_equal(other_conf, B.bits_gate_mi(d_codes, nbins, perms, k_y, (0.5,)))
        B._GATE_MEMO.clear()
        np.testing.assert_array_equal(other_target, B.bits_gate_mi(d_codes, nbins, other_perms, k_y, (0.99,)))


def test_a_view_that_starts_off_word_boundaries_is_keyed_by_its_bytes():
    """A contiguous view at an odd byte offset is read byte by byte: equal content at the same offset in two buffers gives one key, other content another."""
    rng = np.random.default_rng(5)
    host = rng.integers(0, 50, 10_001).astype(np.uint8)
    a, b = cp.asarray(host), cp.asarray(host.copy())
    ka, kb = device_content_key(cp, a[1:]), device_content_key(cp, b[1:])
    assert ka is not None and ka == kb
    host[500] += 1
    assert device_content_key(cp, cp.asarray(host)[1:]) != ka


def test_outside_the_scope_nothing_is_hashed_or_stored(monkeypatch):
    """A gate call outside :func:`gate_memo_scope` (the pair-search chunks, which never repeat) computes no content key and stores nothing; the scope ends with its block."""
    B._GATE_MEMO.clear()
    _y, codes, perms, nbins, k_y = _setup(2)
    keyed = []
    real = B._gate_memo_key
    monkeypatch.setattr(B, "_gate_memo_key", lambda *a: (keyed.append(1), real(*a))[1])
    B.bits_gate_mi(cp.asarray(codes), nbins, perms, k_y, (0.99,))
    assert keyed == [] and len(B._GATE_MEMO) == 0
    with B.gate_memo_scope():
        inside = B.bits_gate_mi(cp.asarray(codes), nbins, perms, k_y, (0.99,))
    assert keyed == [1] and len(B._GATE_MEMO) == 1
    np.testing.assert_array_equal(B.bits_gate_mi(cp.asarray(codes), nbins, perms, k_y, (0.99,)), inside)
    assert keyed == [1] and not B._GATE_MEMO_SCOPE.get()
