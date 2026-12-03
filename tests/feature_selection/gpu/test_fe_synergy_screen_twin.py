"""Parity of ``_fe_synergy_screen_twin_gpu.combo_mm_mi_dev`` against the host ``_combo_mm_mi_njit``."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._fe_synergy_screen import _combo_mm_mi_njit
from mlframe.feature_selection.filters._fe_synergy_screen_twin_gpu import _cuda_available, combo_mm_mi_dev

pytestmark = pytest.mark.skipif(not _cuda_available(), reason="no CUDA device")


@pytest.mark.parametrize("real,tol", [("double", 1e-9), ("float", 1e-5)])
@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("seed", [0, 1])
def test_device_matches_host(seed, order, real, tol):
    """Device combined MI matches the host _combo_mm_mi_njit for orders 1 to 3 within the precision tolerance."""
    rng = np.random.default_rng(seed)
    n, kt = 20000, 3
    cards = [6, 5, 4][:order]
    codes = np.stack([rng.integers(0, c, n) for c in cards], axis=1).astype(np.int64)
    target = rng.integers(0, kt, n).astype(np.int64)
    n_cells = int(np.prod(cards))
    host = float(_combo_mm_mi_njit(codes, np.asarray(cards, dtype=np.int64), target, kt, n_cells))
    dev = combo_mm_mi_dev(codes, cards, target, kt, n_cells, real)
    err = abs(dev - host)
    print(f"synergy_mm real={real} order={order} seed={seed} host={host:.6f} dev={dev:.6f} abs_err={err:.3e}")
    assert err < tol, err


def test_xor_pair_detected_on_device():
    """The device MI of an XOR pair of binary columns is above 0.5."""
    rng = np.random.default_rng(7)
    n = 8000
    a = rng.integers(0, 2, n).astype(np.int64)
    b = rng.integers(0, 2, n).astype(np.int64)
    y = (a ^ b).astype(np.int64)
    dev = combo_mm_mi_dev(np.stack([a, b], axis=1), [2, 2], y, 2, 4, "double")
    assert dev > 0.5
