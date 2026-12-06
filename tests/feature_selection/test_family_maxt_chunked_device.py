"""A family whose bit sets do not fit the card together is scored on the device in column blocks, with the observed values, null maxima and pass flags of the whole-family run."""

from __future__ import annotations

import numpy as np
import pytest


def _cupy():
    """cupy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    if not cp.cuda.is_available():
        pytest.skip("no CUDA device")
    return cp


def _family(n: int, k: int, seed: int) -> tuple:
    """``(codes (n, k) int8, y (n,) int64)``: columns of 6-12 levels, a binary y depending weakly on the first column."""
    rng = np.random.default_rng(seed)
    levels = rng.integers(6, 13, k)
    codes = np.stack([rng.integers(0, int(lv), n) for lv in levels], axis=1).astype(np.int8)
    y = ((codes[:, 0] > 7).astype(np.int64) ^ (rng.random(n) < 0.35)).astype(np.int64)
    return codes, y


def test_chunked_family_equals_whole_family(monkeypatch):
    """Observed MI, null maxima (same generator state) and the generator's final state of the block-wise family equal the whole family's."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as bits
    from mlframe.feature_selection.filters import _family_maxt_gate_device as G

    codes, y = _family(6000, 50, seed=1)
    dev = [cp.asarray(codes[:, :20]), cp.asarray(codes[:, 20:])]
    whole = G._FamilyOnDevice(cp, dev, y, 2)
    rng_a = np.random.default_rng(7)
    ref_null = whole.null_max(40, rng_a)
    words = (6000 + 63) // 64
    monkeypatch.setattr(bits, "_BUDGET_CAP_BYTES", 12 * words * 8 * 7)  # about seven columns per block
    with pytest.raises(G._TooBigError):
        G._FamilyOnDevice(cp, dev, y, 2)
    chunked = G._build_family(cp, dev, y, 2)
    assert isinstance(chunked, G._ChunkedFamily) and len(chunked.blocks) > 3
    np.testing.assert_allclose(chunked.observed(), whole.observed(), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(chunked.nx_occ, whole.nx_occ)
    rng_b = np.random.default_rng(7)
    np.testing.assert_allclose(chunked.null_max(40, rng_b), ref_null, rtol=0, atol=1e-12)
    assert rng_a.bit_generator.state == rng_b.bit_generator.state


def test_chunked_gate_flags_equal_whole_gate(monkeypatch):
    """The pass flags of the device gate are the same whether the family fits the card at once or is scored in blocks."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as bits
    from mlframe.feature_selection.filters import _family_maxt_gate_device as G
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_chunk_codes import ChunkCodes, LazyCodeColumn

    codes, y = _family(6000, 60, seed=4)
    chunk = ChunkCodes(np.empty_like(codes), cp.asarray(codes), [False])
    batches = [LazyCodeColumn(chunk, j) for j in range(codes.shape[1])]
    whole = G.family_pass_batches_device(batches, y, 0.01, 199, 0)
    assert whole is not None
    words = (6000 + 63) // 64
    monkeypatch.setattr(bits, "_BUDGET_CAP_BYTES", 12 * words * 8 * 9)
    chunked = G.family_pass_batches_device(batches, y, 0.01, 199, 0)
    assert chunked == whole


def test_a_block_that_stops_fitting_is_scored_in_halves_with_the_same_answer(monkeypatch):
    """When the card gives room away after the block width was chosen, a block that no longer fits is scored as two halves: same observed values, null maxima and generator state as the blocks that fit."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _batch_mi_noise_gate_bits as bits
    from mlframe.feature_selection.filters import _family_maxt_gate_device as G

    codes, y = _family(6000, 40, seed=2)
    dev = [cp.asarray(codes[:, :15]), cp.asarray(codes[:, 15:])]
    words = (6000 + 63) // 64
    monkeypatch.setattr(bits, "_BUDGET_CAP_BYTES", 12 * words * 8 * 8)  # about eight columns per block
    ref = G._build_family(cp, dev, y, 2)
    assert isinstance(ref, G._ChunkedFamily)
    rng_a = np.random.default_rng(3)
    ref_null = ref.null_max(30, rng_a)

    real = G._FamilyOnDevice
    wide_refusals = []

    class Tight(real):  # type: ignore[valid-type, misc]
        """A family that refuses a block of more than five columns, as a card that lost room since the width was chosen."""

        def __init__(self, cp_, parts, y_, n_y_):
            if sum(int(d.shape[1]) for d in parts) > 5:
                wide_refusals.append(1)
                raise G._TooBigError("bit sets do not fit the card")
            super().__init__(cp_, parts, y_, n_y_)

    monkeypatch.setattr(G, "_FamilyOnDevice", Tight)
    tight = G._ChunkedFamily(cp, dev, y, 2)
    assert wide_refusals
    np.testing.assert_allclose(tight.observed(), ref.observed(), rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(tight.nx_occ, ref.nx_occ)
    rng_b = np.random.default_rng(3)
    np.testing.assert_allclose(tight.null_max(30, rng_b), ref_null, rtol=0, atol=1e-12)
    assert rng_a.bit_generator.state == rng_b.bit_generator.state
