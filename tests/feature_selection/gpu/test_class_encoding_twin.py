"""Device joint frequencies and joint entropy of a column pair match the host ``joint_freqs_2var`` and ``joint_entropy_2var`` for two seeds; max abs errors are printed."""

from __future__ import annotations

import numpy as np
import pytest

from tests.feature_selection.gpu._gpu_support import has_device

from mlframe.feature_selection.filters._class_encoding_twin_gpu import joint_entropy_2var_dev, joint_freqs_2var_dev
from mlframe.feature_selection.filters.info_theory._class_encoding import joint_entropy_2var, joint_freqs_2var


def _needs_gpu():
    """Skip when no usable CUDA device is visible."""
    cp = pytest.importorskip("cupy")
    if not has_device(cp):
        pytest.skip("no usable CUDA device")


def _data(seed, n=5000, F=4):
    """An ordinal-encoded matrix with unequal per-column bin counts, and the bin counts."""
    rng = np.random.default_rng(seed)
    nbins = np.array([5, 3, 7, 4])
    X = np.column_stack([rng.integers(0, nbins[c], n) for c in range(F)]).astype(np.int32)
    return X, nbins


@pytest.mark.parametrize("seed", [0, 1])
def test_joint_entropy_device_matches_host(seed):
    """``joint_entropy_2var_dev`` matches the host ``joint_entropy_2var`` for three column pairs within 1e-9."""
    _needs_gpu()
    X, nb = _data(seed)
    errs = []
    for ia, ib in [(0, 1), (2, 3), (1, 2)]:
        host = float(joint_entropy_2var(X, ia, ib, int(nb[ia]), int(nb[ib])))
        dev = joint_entropy_2var_dev(X, ia, ib, int(nb[ia]), int(nb[ib]))
        assert dev is not None
        errs.append(abs(host - dev))
    max_err = max(errs)
    print(f"seed {seed} joint entropy max abs error {max_err}")
    assert max_err < 1e-9


@pytest.mark.parametrize("seed", [0, 1])
def test_joint_freqs_device_matches_host(seed):
    """``joint_freqs_2var_dev`` matches the host ``joint_freqs_2var`` table for three column pairs, with the same shape and within 1e-12."""
    _needs_gpu()
    X, nb = _data(seed)
    errs = []
    for ia, ib in [(0, 1), (2, 3), (1, 2)]:
        host = joint_freqs_2var(X, ia, ib, int(nb[ia]), int(nb[ib]))
        dev = joint_freqs_2var_dev(X, ia, ib, int(nb[ia]), int(nb[ib]))
        assert dev is not None
        assert host.shape == dev.shape
        errs.append(float(np.max(np.abs(host - dev))) if host.size else 0.0)
    max_err = max(errs)
    print(f"seed {seed} joint freqs max abs error {max_err}")
    assert max_err < 1e-12


@pytest.mark.parametrize("block_bytes", [16, 4096])
def test_row_block_streaming_matches_host(monkeypatch, block_bytes):
    """A matrix above the resident budget streams the two class columns in row blocks (several launches) and gives the host's entropy and frequencies."""
    _needs_gpu()
    import mlframe.feature_selection.filters._class_encoding_twin_gpu as twin

    monkeypatch.setattr(twin, "_BLOCK_BYTES", block_bytes)
    X, nb = _data(5)
    for ia, ib in [(0, 1), (2, 3)]:
        host_h = float(joint_entropy_2var(X, ia, ib, int(nb[ia]), int(nb[ib])))
        assert abs(host_h - joint_entropy_2var_dev(X, ia, ib, int(nb[ia]), int(nb[ib]))) < 1e-9
        host_f = joint_freqs_2var(X, ia, ib, int(nb[ia]), int(nb[ib]))
        np.testing.assert_allclose(joint_freqs_2var_dev(X, ia, ib, int(nb[ia]), int(nb[ib])), host_f, rtol=0, atol=1e-12)


def test_out_of_range_class_id_raises_when_streaming(monkeypatch):
    """The streamed path raises on a class id outside its declared range, as the host does."""
    _needs_gpu()
    import mlframe.feature_selection.filters._class_encoding_twin_gpu as twin

    monkeypatch.setattr(twin, "_BLOCK_BYTES", 16)
    X, nb = _data(6)
    with pytest.raises(ValueError):
        joint_entropy_2var_dev(X, 0, 1, 2, int(nb[1]))
