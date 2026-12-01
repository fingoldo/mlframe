"""The bit-set family gate takes columns of more than 32 bins (packed one 32-bin tile per launch): the rice and knuth rules give 34 to 60 bins at 5000 to 20000 rows, and above 32 the pair
family gate ran on the host (about 120 s a pair at 5000 rows). The tiled pack gives the same bit sets, so the device observed MI and the pass flags equal the host gate's."""

from __future__ import annotations

import numpy as np
import pytest


def _cupy():
    """cupy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1)
    except Exception:  # no usable device
        pytest.skip("no CUDA device")
    return cp


def _family(n: int, k: int, levels: int, seed: int) -> tuple:
    """``(codes (n, k) int8, y (n,) int64)``: k columns of up to ``levels`` codes, 10-class y depending on the first column."""
    rng = np.random.default_rng(seed)
    codes = rng.integers(0, levels, size=(n, k)).astype(np.int8)
    y = ((codes[:, 0].astype(np.int64) * 10 // levels + rng.integers(0, 3, n)) % 10).astype(np.int64)
    return codes, y


@pytest.mark.parametrize("levels", [33, 47, 64, 100])
def test_tiled_pack_gives_the_one_launch_bit_sets(levels):
    """The bit sets and bin counts of a tiled pack equal those of a single all-bins launch (compiled with every bin in registers) for every column."""
    cp = _cupy()
    from mlframe.feature_selection.filters._batch_mi_noise_gate_bits import _C_TYPES, _pack_module, pack_tiles

    codes, _y = _family(3000, 7, levels, seed=levels)
    dev = cp.asarray(codes)
    n, k = codes.shape
    words = (n + 63) // 64
    out = []
    for tiles in ([(0, levels)], pack_tiles(levels)):
        bits = cp.zeros((levels, words, k), dtype=cp.uint64)
        px = cp.zeros((k, levels), dtype=cp.int64)
        for b0, capt in tiles:
            fn = _pack_module(cp, levels, 10, _C_TYPES[codes.dtype], b0, capt).get_function("pack_bins")
            fn(((k + 127) // 128, words), (128,), (dev, np.int64(n), np.int32(k), np.int32(0), np.int32(k), np.int32(words), np.int32(k), np.int32(0), bits, px))
        out.append((cp.asnumpy(bits), cp.asnumpy(px)))
    assert len(pack_tiles(levels)) > 1
    np.testing.assert_array_equal(out[0][0], out[1][0])
    np.testing.assert_array_equal(out[0][1], out[1][1])
    np.testing.assert_array_equal(out[1][1], np.stack([np.bincount(codes[:, j], minlength=levels) for j in range(k)]))


def test_device_gate_applies_above_32_bins_and_decides_like_the_host(monkeypatch):
    """A family of 48-level columns: the device gate answers (it declined above 32 bins before) and its pass flags equal the host gate's."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _family_maxt_gate as gate
    from mlframe.feature_selection.filters import _family_maxt_gate_device as dev_gate
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_chunk_codes import ChunkCodes, LazyCodeColumn

    codes, y = _family(5000, 60, 48, seed=4)
    chunk = ChunkCodes(np.empty_like(codes), cp.asarray(codes), [False])
    batches = [LazyCodeColumn(chunk, j) for j in range(codes.shape[1])]
    seen = {}
    real = dev_gate.family_pass_batches_device

    def spy(*args, **kwargs):
        """The real device gate; remembers whether it answered."""
        seen["answer"] = real(*args, **kwargs)
        return seen["answer"]

    monkeypatch.setattr(dev_gate, "family_pass_batches_device", spy)
    on_device = gate.family_pass_batches(batches, y, alpha=0.01, n_perm=199)
    assert seen["answer"] is not None, "the device gate must apply to 48-bin columns"
    monkeypatch.setattr(dev_gate, "family_pass_batches_device", lambda *a, **k: None)
    on_host = gate.family_pass_batches(batches, y, alpha=0.01, n_perm=199)
    assert on_device == on_host


def test_host_code_batches_are_uploaded_and_decided_like_the_host_gate(monkeypatch):
    """Plain host code matrices (the recompute path at small n bins on the host) go to the device gate in one upload; the pass flags equal the host gate's."""
    _cupy()
    from mlframe.feature_selection.filters import _family_maxt_gate as gate
    from mlframe.feature_selection.filters import _family_maxt_gate_device as dev_gate

    codes, y = _family(5000, 60, 40, seed=5)
    batches = [np.ascontiguousarray(codes[:, j : j + 6]) for j in range(0, 60, 6)]
    seen = {}
    real = dev_gate.family_pass_batches_device

    def spy(*args, **kwargs):
        """The real device gate; remembers whether it answered."""
        seen["answer"] = real(*args, **kwargs)
        return seen["answer"]

    monkeypatch.setattr(dev_gate, "family_pass_batches_device", spy)
    on_device = gate.family_pass_batches(batches, y, alpha=0.01, n_perm=199)
    assert seen["answer"] is not None, "host batches must be uploaded to the device gate"
    monkeypatch.setattr(dev_gate, "family_pass_batches_device", lambda *a, **k: None)
    on_host = gate.family_pass_batches(batches, y, alpha=0.01, n_perm=199)
    assert on_device == on_host
