"""Version 2 of the feature-major pair-MI kernel (one atomic a row, the x marginal formed from the table) gives version 1's MI to the bit, on both upload paths."""

from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from mlframe.feature_selection.filters import _batch_pair_mi_cuda_fm as F

pytestmark = pytest.mark.gpu


def _case(n: int, bins: "list[int]", ky: int, n_pairs: int, seed: int):
    """Byte codes of columns with the given bin counts, the first ``n_pairs`` pairs of them, a ``ky``-class target and its frequencies."""
    rng = np.random.default_rng(seed)
    nb = np.array([bins[i % len(bins)] for i in range(max(4, len(bins)))], dtype=np.int32)
    x = np.stack([rng.integers(0, b, n) for b in nb], axis=1).astype(np.int8)
    ii, jj = np.triu_indices(nb.shape[0], 1)
    pa, pb = ii[:n_pairs].astype(np.int64), jj[:n_pairs].astype(np.int64)
    y = rng.integers(0, ky, n).astype(np.int64)
    return x, pa, pb, nb, y, np.bincount(y, minlength=ky).astype(np.float64) / n


def _v1_v2(monkeypatch, args, ran=None):
    """``(version 1, version 2)`` MI vectors of one case; ``ran`` collects the class counts the version-2 kernel was built for."""
    monkeypatch.setenv("MLFRAME_PAIR_FM_V2", "0")
    v1 = F.batch_pair_mi_cuda_feature_major(*args)
    monkeypatch.setenv("MLFRAME_PAIR_FM_V2", "1")
    if ran is not None:
        real = F._get_kernel_v2

        def spy(n_classes_y):
            """Record the build, then return the production kernel."""
            ran.append(int(n_classes_y))
            return real(n_classes_y)

        monkeypatch.setattr(F, "_get_kernel_v2", spy)
    return v1, F.batch_pair_mi_cuda_feature_major(*args)


@pytest.mark.parametrize("ky", [2, 3, 7])
@pytest.mark.parametrize("n", [1, 5, 16, 33, 4_000, 4_011, 70_001])
def test_version_2_equals_version_1_to_the_bit(monkeypatch, ky, n):
    """Row counts below a word, at and around sixteen rows, and large: the counts are the same integers and the finalising arithmetic is the same, so the MI is the same double."""
    args = _case(n, [2, 5, 18, 30], ky, 6, seed=n % 101 + ky)
    ran: list = []
    v1, v2 = _v1_v2(monkeypatch, args, ran)
    assert ran == [ky]
    assert np.array_equal(v1, v2)


def test_version_2_on_the_host_gathered_path(monkeypatch):
    """When the VRAM cushion refuses the whole matrix the columns are gathered on the host in operand blocks (padded to 16 rows for version 2): the same MI."""
    import mlframe.feature_selection.filters._fe_gpu_vram as vram

    monkeypatch.setattr(vram, "fe_gpu_has_vram_cushion", lambda *_a, **_k: False)
    args = _case(9_013, [2, 18, 30], 2, 6, seed=4)
    v1, v2 = _v1_v2(monkeypatch, args)
    assert np.array_equal(v1, v2)
    assert np.abs(v2).max() > 0.0
