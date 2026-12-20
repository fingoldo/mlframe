"""The bounded candidate-code pool returns the codes and fingerprints of the one-shot binner, from the device share and from the host spill."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _cand_code_pool as P
from mlframe.feature_selection.filters._bin_fingerprint_gpu import pool_fingerprints
from mlframe.feature_selection.filters._mi_greedy_cmi_fe_binning import _qbin_float_dtype
from mlframe.feature_selection.filters._qbin_block_gpu import resident_qbin_codes_block


@pytest.mark.parametrize("device_bytes", [0, 10**9])
def test_pool_matches_one_shot_block_codes(monkeypatch, device_bytes):
    """Tiny blocks (3 columns) and a device share of 0 (everything on the host) or ample give the same widened codes and fingerprints."""
    monkeypatch.setattr(P, "_DEVICE_POOL_BYTES", device_bytes)
    rng = np.random.default_rng(0)
    cols = [rng.standard_normal(3000).astype(np.float32) for _ in range(10)]
    cols[4][::7] = np.nan
    names = [f"c{i}" for i in range(10)]
    ref = resident_qbin_codes_block(cols, 16, _qbin_float_dtype())
    ref_fp = pool_fingerprints(cp, ref)
    got = P.bin_candidate_pool(cp, names, cols, 16, _qbin_float_dtype(), resident_qbin_codes_block, pool_fingerprints, 3 * 8 * 3000)
    assert got is not None
    pool, fps = got
    assert [fps[n] for n in names] == ref_fp
    assert len(pool) == 10 and pool.get("nope") is None
    for n, r in zip(names, ref):
        w = pool[n]
        assert w.dtype == cp.int64
        np.testing.assert_array_equal(cp.asnumpy(w), cp.asnumpy(r))


def test_stack_gives_the_columns_in_order_with_one_upload_for_the_host_part(monkeypatch):
    """``stack`` equals the per-column widened stack for host-spilled, device-held and mixed pools, in the order asked, and the host columns go up as a single block."""
    rng = np.random.default_rng(1)
    cols = [rng.standard_normal(2000).astype(np.float32) for _ in range(12)]
    names = [f"c{i}" for i in range(12)]
    uploads: list = []
    orig = cp.asarray

    def spy(a, *x, **k):
        """Record uploads of host uint8 blocks."""
        if isinstance(a, np.ndarray) and a.dtype == np.uint8:
            uploads.append(a.shape)
        return orig(a, *x, **k)

    for device_bytes in (0, 10**9, 2000 * 4):
        monkeypatch.setattr(P, "_DEVICE_POOL_BYTES", device_bytes)
        pool, _fps = P.bin_candidate_pool(cp, names, cols, 16, _qbin_float_dtype(), resident_qbin_codes_block, pool_fingerprints, 3 * 8 * 2000)
        order = [names[i] for i in (7, 0, 3, 11, 5)]
        want = cp.stack([pool[nm] for nm in order], axis=1)
        uploads.clear()
        monkeypatch.setattr(cp, "asarray", spy)
        got = P.stack_candidates(pool, order)
        monkeypatch.setattr(cp, "asarray", orig)
        assert got.dtype == cp.int64 and got.shape == want.shape
        np.testing.assert_array_equal(cp.asnumpy(got), cp.asnumpy(want))
        assert len(uploads) <= 1, uploads
    plain = {nm: cp.asarray(np.arange(5, dtype=np.int64) + i) for i, nm in enumerate("ab")}
    np.testing.assert_array_equal(cp.asnumpy(P.stack_candidates(plain, ["b", "a"])), np.stack([np.arange(5) + 1, np.arange(5)], axis=1))


def test_host_spill_of_a_block_is_one_read_back(monkeypatch):
    """A block of 6 candidates spilled to the host is read back as one transfer, and the stored codes equal the one-by-one ``put`` ones."""
    monkeypatch.setattr(P, "_DEVICE_POOL_BYTES", 0)
    rng = np.random.default_rng(2)
    cols = [cp.asarray(rng.integers(0, 12, 2500)) for _ in range(6)]
    names = [f"c{i}" for i in range(6)]
    calls: list = []
    orig = cp.asnumpy
    monkeypatch.setattr(cp, "asnumpy", lambda a, *x, **k: (calls.append(tuple(a.shape)), orig(a, *x, **k))[1])
    block = P.CandidateCodePool(cp, 0)
    block.put_block(names, cols, np.uint8)
    assert calls == [(6, 2500)]
    single = P.CandidateCodePool(cp, 0)
    for nm, c in zip(names, cols):
        single.put(nm, c, np.uint8)
    for nm in names:
        np.testing.assert_array_equal(cp.asnumpy(block[nm]), cp.asnumpy(single[nm]))


def test_stack_of_device_columns_equals_the_per_column_widening():
    """With every column on the device the stack is one pass; it holds the same ``(n, k)`` int64 matrix as the widened columns side by side, in the given order."""
    rng = np.random.default_rng(3)
    pool = P.CandidateCodePool(cp, 10**9)
    raw = {f"c{i}": rng.integers(0, 12, 4000).astype(np.uint8) for i in range(9)}
    for nm, v in raw.items():
        pool[nm] = cp.asarray(v)
    order = ["c5", "c0", "c8", "c1"]
    got = pool.stack(order)
    assert got.dtype == cp.int64 and got.shape == (4000, 4) and got.flags.c_contiguous
    assert np.array_equal(cp.asnumpy(got), np.stack([raw[nm].astype(np.int64) for nm in order], axis=1))


def test_block_partly_on_the_device_keeps_the_first_columns_and_spills_the_rest():
    """With room for 2 of 5 same-shape candidates the first two stay on the device, the other three go to the host in one read-back, and every stored column equals the one-by-one ``put`` result."""
    rng = np.random.default_rng(5)
    cols = [cp.asarray(rng.integers(0, 12, 2000)) for _ in range(5)]
    names = [f"c{i}" for i in range(5)]
    block = P.CandidateCodePool(cp, 2 * 2000)
    block.put_block(names, cols, np.uint8)
    single = P.CandidateCodePool(cp, 2 * 2000)
    for nm, c in zip(names, cols):
        single.put(nm, c, np.uint8)
    on_device = [isinstance(dict.__getitem__(block, nm), cp.ndarray) for nm in names]
    assert on_device == [True, True, False, False, False]
    assert block._device_left == single._device_left == 0
    for nm in names:
        np.testing.assert_array_equal(cp.asnumpy(block[nm]), cp.asnumpy(single[nm]))
