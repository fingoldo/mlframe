"""The class-tiled family null kernel (v4) serves the label sets the shared-memory kernel cannot hold: same values as v2 where both apply, and the device family gate decides what the host gate decides for 20 label classes."""

from __future__ import annotations

import numpy as np
import pytest


def _cupy():
    """cupy with a usable device, else skip."""
    cp = pytest.importorskip("cupy")
    usable = False
    try:
        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1)
        usable = True
    except Exception:  # no usable device
        usable = False
    if not usable:
        pytest.skip("no CUDA device")
    return cp


def _family(n: int, k: int, classes: int, seed: int) -> tuple:
    """``(codes (n, k) int8, y (n,) int64)``: k code columns of 6-12 levels, y with ``classes`` levels depending weakly on the first column."""
    rng = np.random.default_rng(seed)
    levels = rng.integers(6, 13, k)
    codes = np.stack([rng.integers(0, int(lv), n) for lv in levels], axis=1).astype(np.int8)
    y = np.minimum(classes - 1, (codes[:, 0].astype(np.int64) * classes // 12 + rng.integers(0, 4, n)) % classes).astype(np.int64)
    return codes, y


def test_v4_equals_v2_where_both_apply(monkeypatch):
    """With the same family and labels the observed MI of every column from the class-tiled kernel equals the shared-memory kernel's to the rounding of a double sum."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _family_maxt_cuda_bits as fb
    from mlframe.feature_selection.filters._family_maxt_gate_device import _FamilyOnDevice

    codes, y = _family(3000, 40, 10, seed=1)
    dev = cp.asarray(codes)
    assert fb._v2_applies(cp, 10, (3000 + 63) // 64)
    reference = _FamilyOnDevice(cp, [dev], y, 10).observed()
    monkeypatch.setattr(fb, "_v2_applies", lambda cp_, n_y, words: False)
    tiled = _FamilyOnDevice(cp, [dev], y, 10).observed()
    np.testing.assert_allclose(tiled, reference, rtol=1e-12, atol=1e-12)


def test_v4_serves_what_v2_cannot_hold():
    """At 30000 rows 20 classes do not fit shared memory for v2; the tiled kernel applies and the family object builds on the device."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _family_maxt_cuda_bits as fb
    from mlframe.feature_selection.filters._family_maxt_gate_device import _FamilyOnDevice

    words = (30000 + 63) // 64
    assert not fb._v2_applies(cp, 20, words)
    assert fb._v4_applies(cp, 20, words) and fb.null_kernel_applies(cp, 20, words)
    codes, y = _family(30000, 60, 20, seed=2)
    family = _FamilyOnDevice(cp, [cp.asarray(codes)], y, 20)
    observed = family.observed()
    assert observed.shape == (60,) and np.isfinite(observed).all() and (observed >= 0).all()
    assert family.null_max(8, np.random.default_rng(0)).shape == (8,)


def test_device_gate_decides_like_the_host_gate_for_twenty_classes(monkeypatch):
    """The family-wise pass flags of the device gate (v4, resident lazy columns of one chunk as in the pair search) and of the host gate agree for a 20-class label."""
    cp = _cupy()
    from mlframe.feature_selection.filters import _family_maxt_gate as gate
    from mlframe.feature_selection.filters import _family_maxt_gate_device as dev_gate
    from mlframe.feature_selection.filters._feature_engineering_pairs._pairs_chunk_codes import ChunkCodes, LazyCodeColumn

    codes, y = _family(30000, 80, 20, seed=3)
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
    assert seen["answer"] is not None, "the device gate must apply for 20 classes at 30000 rows"
    monkeypatch.setattr(dev_gate, "family_pass_batches_device", lambda *a, **k: None)
    on_host = gate.family_pass_batches(batches, y, alpha=0.01, n_perm=199)
    assert on_device == on_host
