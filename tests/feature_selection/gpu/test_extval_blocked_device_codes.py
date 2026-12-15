"""When the free VRAM cannot hold the whole external-validation candidate matrix, the device builds and bins it a block of external factors at a time, with the codes of the whole matrix."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters import _device_blocks, _fe_gpu_vram
from tests.conftest import _need_cuda
from mlframe.feature_selection.filters import _gpu_resident_extval as ev

_OPS = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int8)


def _inputs(n: int = 4000, n_ext: int = 7, with_nan: bool = False) -> tuple:
    """A base column and ``n_ext`` external factors (one with missing values when ``with_nan``)."""
    rng = np.random.default_rng(11)
    pa = rng.standard_normal(n)
    exts = [rng.standard_normal(n) * (j + 1) for j in range(n_ext)]
    if with_nan:
        exts[3][::29] = np.nan
    return pa, exts


def _codes(pa, exts, monkeypatch, *, fits: bool, block: "int | None" = None):
    """The host codes with the whole-matrix cushion answered ``fits`` and the first block forced to ``block`` columns."""
    monkeypatch.setattr(_fe_gpu_vram, "fe_gpu_has_vram_cushion", lambda *a, **k: fits)
    if block is not None:
        monkeypatch.setattr(_device_blocks, "first_block", lambda *a, **k: block)
    ev._STACKED_EXT.clear()
    out = ev.gpu_materialise_extval_codes_host(pa, exts, _OPS, 10, dtype=np.int8)
    monkeypatch.undo()
    return out


@pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")
@pytest.mark.parametrize("with_nan", [False, True])
def test_blocked_codes_equal_the_whole_matrix_codes(monkeypatch, with_nan):
    """Blocks of 3, 2 and 1 external factors give the codes the whole matrix gives, finite or with a missing external factor; the blocked path ran (its block sizing was consulted)."""
    pa, exts = _inputs(with_nan=with_nan)
    whole = _codes(pa, exts, monkeypatch, fits=True)
    assert whole is not None, "the device path declined the whole matrix although the cushion check was answered yes"
    sized = []
    for block in (3, 2, 1):
        monkeypatch.setattr(_device_blocks, "first_block", lambda *a, _b=block, **k: sized.append(_b) or _b)
        monkeypatch.setattr(_fe_gpu_vram, "fe_gpu_has_vram_cushion", lambda *a, **k: False)
        ev._STACKED_EXT.clear()
        got = ev.gpu_materialise_extval_codes_host(pa, exts, _OPS, 10, dtype=np.int8)
        monkeypatch.undo()
        assert got is not None and got.shape == whole.shape
        assert np.array_equal(got, whole)
    assert sized == [3, 2, 1]


def test_no_room_for_one_factor_leaves_the_host_path(monkeypatch):
    """A first block of no column returns None, the answer that sends the caller to its host path."""
    pa, exts = _inputs()
    assert _codes(pa, exts, monkeypatch, fits=False, block=0) is None


@pytest.mark.skipif(not _need_cuda(), reason="no usable CUDA device")
def test_a_block_that_runs_out_of_memory_is_halved(monkeypatch):
    """A block that raises an out-of-memory error is retried at half the width, and the codes still equal the whole matrix's."""
    pa, exts = _inputs()
    whole = _codes(pa, exts, monkeypatch, fits=True)
    assert whole is not None, "the device path declined the whole matrix although the cushion check was answered yes"
    real = ev._candidate_matrix
    widths = []

    def flaky(cp_, pa_, bl, ops, n, n_ops, ro, ext_range=None):
        """The candidate builder, failing once for a block wider than 2 factors."""
        lo, hi = ext_range
        widths.append(hi - lo)
        if hi - lo > 2 and len(widths) == 1:
            raise cp.cuda.memory.OutOfMemoryError(1 << 30, 0)
        return real(cp_, pa_, bl, ops, n, n_ops, ro, ext_range=ext_range)

    monkeypatch.setattr(ev, "_candidate_matrix", flaky)
    got = _codes(pa, exts, monkeypatch, fits=False, block=4)
    assert widths[0] == 4 and widths[1] == 2
    assert got is not None and np.array_equal(got, whole)
