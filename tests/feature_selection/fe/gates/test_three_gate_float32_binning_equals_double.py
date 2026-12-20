"""A float32 engineered block is binned from its float32 values and gives the codes of its double-precision copy, with and without the device quantile coder."""

from __future__ import annotations

import numpy as np
import pytest

from mlframe.feature_selection.filters import _orthogonal_three_gate_mi_fe as gate


def _block(n: int = 6000, k: int = 12) -> np.ndarray:
    """Float32 columns: continuous, rounded (tied edges), constant, and one with a NaN so it takes the per-column route."""
    rng = np.random.default_rng(3)
    m = rng.normal(size=(n, k)).astype(np.float32)
    m[:, 1] = np.round(m[:, 1], 1)
    m[:, 2] = 1.5
    m[:, 3] = (m[:, 3] > 0).astype(np.float32)
    m[7, 4] = np.nan
    return m


@pytest.mark.parametrize("device", ["0", "1"])
def test_float32_block_codes_equal_those_of_its_double_copy(monkeypatch, device):
    """The same codes from the float32 matrix as from ``float64`` of it, whichever side codes the finite columns."""
    monkeypatch.setenv("MLFRAME_QUANTILE_CODES_DEVICE", device)
    m = _block()
    got = gate._quantile_bin_batched(m, 10, dtype=np.uint8)
    want = gate._quantile_bin_batched(m.astype(np.float64), 10, dtype=np.uint8)
    assert np.array_equal(got, want)
