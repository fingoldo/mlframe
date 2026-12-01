"""The device conditional-MI null of the partner gate equals the host kernel's (counts are integers, the sums agree to rounding), and the gate's verdicts do not depend on the path."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._mrmr_fe_step import _conditional_maxt as C
from mlframe.feature_selection.filters._mrmr_fe_step._conditional_maxt_gpu import conditional_mi_targets_device
from mlframe.feature_selection.filters._mrmr_fe_step import _conditional_maxt_gpu as C_gpu


def _device_ok() -> bool:
    """Whether a CUDA device answers."""
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:  # no driver: skipped
        return False


pytestmark = pytest.mark.skipif(not _device_ok(), reason="no CUDA device")


def _inputs(seed=0, n=4000, p=30, ky=3, kz=5):
    """Random ordinal codes of different widths, a conditioning column and several targets (the first is the observed one)."""
    rng = np.random.default_rng(seed)
    widths = rng.integers(2, 9, p).astype(np.int64)
    codes = np.stack([rng.integers(0, int(w), n) for w in widths]).astype(np.int16)
    z = rng.integers(0, kz, n).astype(np.int64)
    targets = rng.integers(0, ky, (6, n)).astype(np.int64)
    return codes, widths, targets, z, ky, kz


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_device_values_equal_the_host_kernel(seed):
    """Every (target, column) value agrees with the host kernel to rounding."""
    codes, widths, targets, z, ky, kz = _inputs(seed)
    got = conditional_mi_targets_device(codes, widths, targets, z, ky, kz)
    assert got is not None and got.shape == (targets.shape[0], codes.shape[0])
    for b in range(targets.shape[0]):
        want = np.empty(codes.shape[0])
        C._conditional_mi_columns(codes, widths, targets[b], z, ky, kz, want)
        np.testing.assert_allclose(got[b], want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ky", [17, 20, 32])
def test_device_values_equal_the_host_kernel_for_up_to_32_label_classes(ky):
    """A continuous target has 20 label classes: the 32-class kernel build gives the host kernel's values (it used to decline above 16 classes, so a continuous fit counted the whole null on the host)."""
    codes, widths, targets, z, _, kz = _inputs(7, n=6000, p=24, ky=ky, kz=6)
    got = conditional_mi_targets_device(codes, widths, targets, z, ky, kz)
    assert got is not None and got.shape == (targets.shape[0], codes.shape[0])
    for b in range(targets.shape[0]):
        want = np.empty(codes.shape[0])
        C._conditional_mi_columns(codes, widths, targets[b], z, ky, kz, want)
        np.testing.assert_allclose(got[b], want, rtol=0, atol=1e-12)


def test_more_than_32_label_classes_still_decline_to_the_host():
    """Beyond the 32-class build the host kernel answers."""
    codes, widths, targets, z, _, kz = _inputs(8, n=3000, p=10, ky=33, kz=4)
    assert conditional_mi_targets_device(codes, widths, targets, z, 33, kz) is None


def test_oversized_tables_decline_to_the_host():
    """A table beyond the shared-memory cap or too many strata returns None (the host kernel answers)."""
    codes, widths, targets, z, ky, kz = _inputs(3)
    assert conditional_mi_targets_device(codes, np.full_like(widths, 5000), targets, z, ky, kz) is None
    assert conditional_mi_targets_device(codes, widths, targets, z, ky, 65) is None


def test_gate_verdicts_do_not_depend_on_the_path(monkeypatch):
    """The partner gate gives the same observed values with the device path forced and with it off, and a floor of the same size: the device draws its own within-stratum shuffles."""
    rng = np.random.default_rng(5)
    n, p = 6000, 12
    data = rng.integers(0, 6, (n, p + 1)).astype(np.int8)
    y = (data[:, 0] + data[:, 1] + rng.integers(0, 3, n) > 7).astype(np.int64)
    data = np.ascontiguousarray(data)
    monkeypatch.setattr(C, "DEVICE_MIN_CELLS", 1)
    on = C.ConditionalPartnerGate(data, y, list(range(1, p + 1)), seed=3)._compute(0)
    monkeypatch.setattr(C, "DEVICE_MIN_CELLS", 10**18)
    off = C.ConditionalPartnerGate(data, y, list(range(1, p + 1)), seed=3)._compute(0)
    assert on is not None and off is not None
    np.testing.assert_allclose(on[0], off[0], rtol=0, atol=1e-12)
    assert off[1] * 0.7 < on[1] < off[1] * 1.4


def test_the_default_threshold_sends_a_default_fit_to_the_device():
    """A default fit (100 candidate columns, 100000 rows) is above the device cutoff: the device measured 2.4x faster there (436 against 180 ms per strong operand)."""
    assert 100 * 100_000 >= C.DEVICE_MIN_CELLS


def test_device_null_rows_are_within_stratum_shuffles_of_the_target():
    """Row 0 of the device null is the observed target's CMI; every other row is the CMI of a target permuted inside each stratum (same CMI as the host kernel on the same permuted target is covered above)."""
    codes, widths, targets, z, ky, kz = _inputs(7)
    y = targets[0]
    null = C_gpu.conditional_mi_null_device(codes, widths, y, z, ky, kz, 12, 5)
    assert null is not None and null.shape == (13, codes.shape[0])
    want = np.empty(codes.shape[0])
    C._conditional_mi_columns(codes, widths, y, z, ky, kz, want)
    np.testing.assert_allclose(null[0], want, rtol=0, atol=1e-12)
    assert (null[1:] != null[0]).any()
    assert len({tuple(r) for r in null[1:]}) == 12


@pytest.mark.parametrize("n, p, B, kz, kw, ky", [(3001, 9, 5, 4, 7, 2), (40003, 30, 11, 64, 12, 3), (6, 4, 3, 2, 3, 2)])
def test_the_byte_kernel_equals_version_1_bit_for_bit(n, p, B, kz, kw, ky):
    """Codes that fit a byte go through ``cond_mi_columns_u8`` (3 bytes a row, 4-row loads): the same counts and epilogue as version 1, so the same bits, for row counts
    that are and are not a multiple of 4 and up to 64 strata, on two seeds."""
    import cupy as cp

    from mlframe.feature_selection.filters._mrmr_fe_step import _conditional_maxt_gpu as G

    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        widths = np.full(p, kw, dtype=np.int64)
        widths[::2] = max(2, kw - 2)
        codes = np.minimum(rng.integers(0, kw, (p, n)), widths[:, None] - 1).astype(np.int16)
        targets = rng.integers(0, ky, (B, n)).astype(np.int32)
        z = rng.integers(0, kz, n).astype(np.int32)
        got = G.conditional_mi_targets_device(codes, widths, targets, z, ky, kz)
        max_w = int(widths.max())
        out = cp.empty((B, p), dtype=cp.float64)
        G._kernel(cp)((p * B,), (256,), (cp.asarray(codes), cp.asarray(widths), cp.asarray(targets), cp.asarray(z), np.int32(n), np.int32(p), np.int32(B), np.int32(ky), np.int32(kz), np.int32(max_w), out), shared_mem=kz * max_w * ky * 4)  # launch-ok: version 1's fixed block
        assert got is not None and np.array_equal(got, cp.asnumpy(out))
