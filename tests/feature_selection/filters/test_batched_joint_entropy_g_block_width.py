"""The tiled global-scratch joint-entropy launch refuses a block narrower than its column group (driven on CPU with a numpy-backed cupy stand-in)."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest


@pytest.fixture
def numpy_cupy(monkeypatch):
    """A cupy stand-in backed by numpy with a device that reports an L2 size and kernels that record their launches."""
    cp = types.ModuleType("cupy")
    cp.__dict__.update({k: getattr(np, k) for k in dir(np) if not k.startswith("__")})
    cp.asnumpy = np.asarray  # type: ignore[attr-defined]
    device = types.SimpleNamespace(attributes={"L2CacheSize": 1 << 22})
    cp.cuda = types.SimpleNamespace(Device=lambda: device)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cupy", cp)
    return cp


def _run(monkeypatch, block_width):
    """Launch the tiled variant (a 20-cell joint) with ``_tree_block`` answering ``block_width``; returns the launch log."""
    from mlframe.feature_selection.filters import _fe_batched_mi_cmi as mod

    launches: list = []

    def kernel(grid, block, args):
        """Record the launch geometry."""
        launches.append((grid, block))

    monkeypatch.setattr(mod, "kernel_entropy_g", lambda cp, real: kernel)
    monkeypatch.setattr(mod, "kernel_entropy_g_wide", lambda cp, real: kernel)
    monkeypatch.setattr(mod, "_tree_block", lambda *a, **k: block_width)
    mod._BATCHED_JOINT_ENTROPY_G_KERNEL.clear()
    X = np.zeros((50, 16), dtype=np.int64)
    try:
        mod.batched_joint_entropy_global(X, np.zeros(50, dtype=np.int64), 4, 5, 1 / 50, 4)
    finally:
        mod._BATCHED_JOINT_ENTROPY_G_KERNEL.clear()
    return launches


def test_block_narrower_than_group_raises(monkeypatch, numpy_cupy):
    """A block of 4 threads under 8 columns per block would count no row: the launch raises instead of returning zeros."""
    with pytest.raises(ValueError, match="below the column group"):
        _run(monkeypatch, 4)


def test_block_at_group_width_launches(monkeypatch, numpy_cupy):
    """A block as wide as the group launches."""
    assert len(_run(monkeypatch, 8)) == 1
