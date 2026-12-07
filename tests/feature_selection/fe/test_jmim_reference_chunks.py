"""The device JMIM scorer uploads each reference once, in chunks that fit the stage room; the chunking must not change the scores."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _device_sort_safe as D
from mlframe.feature_selection.filters import _orthogonal_jmim_fe as J


def _inputs(n: int = 4000, k: int = 5, r: int = 4, seed: int = 0):
    """Binned candidates, references and a binary target."""
    rng = np.random.default_rng(seed)
    eng = [rng.integers(0, 8, n).astype(np.uint8) for _ in range(k)]
    sel = [rng.integers(0, 6, n).astype(np.uint8) for _ in range(r)]
    y = (rng.random(n) < 0.4).astype(np.int64)
    return eng, [8] * k, y, 2, sel, [6] * r


def test_chunked_references_give_the_same_scores(monkeypatch):
    """A room that holds one reference per chunk and one candidate per block gives the scores of the roomy run."""
    monkeypatch.setattr(J, "_JMIM_DEVICE_MIN_CELLS", 0)
    args = _inputs()
    roomy = J._jmim_scores_device(*args)
    assert roomy is not None
    n = len(args[2])
    monkeypatch.setattr(D, "device_room", lambda _cp: 4 * (2 * n * 8) + 8 * n)  # a quarter of it is two references of 8 bytes per row
    chunked = J._jmim_scores_device(*args)
    assert chunked is not None
    assert np.allclose(chunked, roomy, rtol=0, atol=1e-12, equal_nan=True)


def test_references_are_uploaded_once_per_chunk(monkeypatch):
    """With room for every reference and a one-candidate block, the references still go up as one block."""
    monkeypatch.setattr(J, "_JMIM_DEVICE_MIN_CELLS", 0)
    args = _inputs(k=6, r=3)
    n = len(args[2])
    monkeypatch.setattr(D, "device_room", lambda _cp: 8 * n * 2 * 3 * 4 + 8 * n * 8)
    sizes = []
    orig = cp.asarray

    def spy(a, *x, **kw):
        """Record the integer uploads of the references (bytes when the codes fit, widened on the device)."""
        if isinstance(a, np.ndarray) and a.dtype.kind in "iu":
            sizes.append(a.shape)
        return orig(a, *x, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    assert J._jmim_scores_device(*args) is not None
    assert (3, n) in sizes, f"references were not uploaded as one (3, n) block: {sizes}"
    assert sum(1 for s in sizes if s == (3, n)) == 1


def test_candidate_codes_of_one_block_go_up_once_for_all_chunks(monkeypatch):
    """Candidates that form one block are uploaded once, not once per chunk of references, and the scores equal the roomy run's."""
    monkeypatch.setattr(J, "_JMIM_DEVICE_MIN_CELLS", 0)
    args = _inputs(k=5, r=4)
    n = len(args[2])
    roomy = J._jmim_scores_device(*args)
    monkeypatch.setattr(D, "device_room", lambda _cp: 4 * (2 * n * 8) * 1 + 8 * n * 8)  # two references per chunk, every candidate in one block
    sizes = []
    orig = cp.asarray

    def spy(a, *x, **kw):
        """Record the integer uploads of candidate codes."""
        if isinstance(a, np.ndarray) and a.dtype.kind in "iu":
            sizes.append(a.shape)
        return orig(a, *x, **kw)

    monkeypatch.setattr(cp, "asarray", spy)
    chunked = J._jmim_scores_device(*args)
    assert chunked is not None
    assert sum(1 for s in sizes if s == (n, 5)) == 1, sizes
    np.testing.assert_allclose(chunked, roomy, rtol=0, atol=1e-12)
