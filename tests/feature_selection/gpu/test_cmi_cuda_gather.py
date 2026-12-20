"""The batched ``I(X; Y | Z)`` reads its candidate codes through the typed gather (one launch, the resident type) and the one-byte packed kernels: the values are bit-identical
to the int32 widening path's for contiguous and scattered candidates, row counts that are not multiples of the 4-row word or the 128-row tile, and one- and two-byte codes."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters.info_theory import _cmi_cuda as cm
from mlframe.feature_selection.filters.info_theory import _cmi_cuda_gather as cg

pytestmark = pytest.mark.skipif(not cm.cupy_available(), reason="no CUDA/cupy GPU available")


@pytest.fixture(autouse=True)
def _gate_open(monkeypatch):
    """Every call takes the device and starts from empty resident caches."""
    monkeypatch.setattr(cm, "_should_use_cuda", lambda *a, **k: True)
    cm.clear_cmi_xc_resident_cache()
    cm.clear_cmi_resident_cache()
    yield
    cm.clear_cmi_xc_resident_cache()
    cm.clear_cmi_resident_cache()


def _matrix(n: int, p: int, nb: int, seed: int = 0, dtype: type = np.int8) -> "tuple[np.ndarray, np.ndarray]":
    """Codes of ``p`` columns (column 0 a binary target, column 1 the conditioning one) of type ``dtype`` (the resident matrix keeps it) and their bin counts."""
    rng = np.random.default_rng(seed)
    data = rng.integers(0, nb, size=(n, p)).astype(dtype)
    data[:, 0] = rng.integers(0, 2, size=n)
    nbins = np.full(p, nb, dtype=np.int64)
    nbins[0] = 2
    return data, nbins


def _dispatch(monkeypatch, data, cand, nbins, gather: str, b4: str) -> np.ndarray:
    """The dispatch under the given ``MLFRAME_CMI_GATHER_KERNEL`` / ``MLFRAME_CMI_GATHER_B4`` switches, from a cold resident cache."""
    monkeypatch.setenv("MLFRAME_CMI_GATHER_KERNEL", gather)
    monkeypatch.setenv("MLFRAME_CMI_GATHER_B4", b4)
    cm.clear_cmi_xc_resident_cache()
    return cm.conditional_mi_batched_dispatch(data, cand, 0, 1, nbins)


@pytest.mark.parametrize("n", [999, 1000, 1027, 4096 + 5])
@pytest.mark.parametrize("order", ["contiguous", "scattered"])
@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.int32])
def test_typed_paths_match_the_int32_path(monkeypatch, n, order, dtype):
    """The generic typed path and the packed one-byte path give the int32 path's values exactly."""
    data, nbins = _matrix(n, 150, 13, dtype=dtype)
    cand = np.arange(2, 150, dtype=np.int64)
    if order == "scattered":
        cand = np.random.default_rng(1).permutation(cand)[:67]
    ref = _dispatch(monkeypatch, data, cand, nbins, "0", "1")
    generic = _dispatch(monkeypatch, data, cand, nbins, "1", "0")
    packed = _dispatch(monkeypatch, data, cand, nbins, "1", "1")
    np.testing.assert_array_equal(generic, ref)
    np.testing.assert_array_equal(packed, ref)


def test_two_byte_codes_take_the_generic_typed_path(monkeypatch):
    """Codes past 255 bins keep a two-byte resident matrix: the typed gather runs in that type, the packed kernels stay out, and the values match the int32 path."""
    rng = np.random.default_rng(3)
    n = 3001
    data = np.stack([rng.integers(0, 2, n), rng.integers(0, 3, n), rng.integers(0, 300, n), rng.integers(0, 280, n)], axis=1).astype(np.int16)
    nbins = np.array([2, 3, 300, 300], dtype=np.int64)
    cand = np.array([2, 3], dtype=np.int64)
    calls: "list[str]" = []
    real = cg._module

    def _spy(cp, dt, b4=False):
        """Record the code type and kernel family each gather asks for."""
        calls.append(f"{np.dtype(dt).name}/{'b4' if b4 else 'generic'}")
        return real(cp, dt, b4)

    ref = _dispatch(monkeypatch, data, cand, nbins, "0", "1")
    monkeypatch.setattr(cg, "_module", _spy)
    got = _dispatch(monkeypatch, data, cand, nbins, "1", "1")
    np.testing.assert_array_equal(got, ref)
    assert calls and all(c.endswith("/generic") and np.dtype(c.split("/")[0]).itemsize == 2 for c in calls), calls


def test_the_packed_kernels_run_for_one_byte_codes(monkeypatch):
    """With one-byte codes the dispatch builds the packed gather and histogram (the fast path ran)."""
    data, nbins = _matrix(2049, 70, 18)
    calls: "list[bool]" = []
    real = cg._module

    def _spy(cp, dt, b4=False):
        """Record whether the packed module was asked for."""
        calls.append(bool(b4))
        return real(cp, dt, b4)

    monkeypatch.setattr(cg, "_module", _spy)
    monkeypatch.setenv("MLFRAME_CMI_GATHER_KERNEL", "1")
    monkeypatch.setenv("MLFRAME_CMI_GATHER_B4", "1")
    cm.conditional_mi_batched_dispatch(data, np.arange(2, 70), 0, 1, nbins)
    assert calls and all(calls), calls


def test_candidate_block_counts_no_int32_copy_for_the_typed_path():
    """The block sizing charges the int32 widening only to the path that makes it."""
    pytest.importorskip("cupy")
    wide = cm._cmi_candidate_block(100_000, 50_000, 648, 1, widened=True)
    narrow = cm._cmi_candidate_block(100_000, 50_000, 648, 1, widened=False)
    assert narrow >= wide
