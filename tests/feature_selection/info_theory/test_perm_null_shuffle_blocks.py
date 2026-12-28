"""The resident order-1 maxT floor runs in blocks of shuffles as well as of candidates when the label matrix does not fit beside one candidate: a shuffle's maximum
does not depend on the other shuffles, so the blocked maxima equal the njit kernel's."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._permutation_null import _floor_blocks, _pooled_gain_floor_perms_njit
from tests.feature_selection.info_theory.test_perm_null_resident_equiv import _make_inputs


def test_the_block_search_halves_the_larger_upload_first():
    """The widest blocks that fit; the larger of the two uploads is halved first, and one candidate with one shuffle that does not fit gives ``(0, 0)``."""
    room = 2 * (10 * 100 + 8 * 1000)

    def has_room(nbytes, sizing):
        """Room for ``room`` bytes, asked as a sizing probe."""
        assert sizing is True
        return nbytes <= room

    assert _floor_blocks(10, 64, 100, 1000, has_room) == (10, 8)  # the shuffles (64 KB) go first; 10 candidates at 100 B then fit beside 8 shuffles
    assert _floor_blocks(10, 64, 100, 0, has_room) == (10, 64)  # device-born shuffles cost no upload
    assert _floor_blocks(3, 2, 10**9, 10**9, has_room) == (0, 0)


def test_a_label_matrix_that_does_not_fit_runs_in_shuffle_blocks(monkeypatch):
    """Room for one candidate block and a quarter of the shuffles: the floor still runs on the device and equals the njit kernel."""
    pytest.importorskip("cupy")
    from tests.conftest import _need_cuda

    if not _need_cuda():
        pytest.skip("no CUDA device")
    import mlframe.feature_selection.filters._fe_gpu_vram as V
    from mlframe.feature_selection.filters import _permutation_null as P

    args = _make_inputs(6000, 6, 40)
    scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, y_perms, inv_n = args
    limit = 2 * (6 * 6000 + 10 * 6000)  # uint8 codes: six candidates and ten shuffles of 6000 rows
    calls = []
    from mlframe.feature_selection.filters import _permutation_null_resident as R

    orig = R.pooled_gain_floor_perms_cupy

    def counted(*a, **_kwargs):
        """The real kernel, its shuffle count recorded."""
        calls.append(int(a[6].shape[0]))
        return orig(*a, **_kwargs)

    monkeypatch.setattr(R, "pooled_gain_floor_perms_cupy", counted)
    monkeypatch.setattr(V, "fe_gpu_has_vram_cushion", lambda nbytes, *a, **k: nbytes <= limit)
    got = P._resident_floor_maxes(scaled_flat, offsets, joint_card, h_x, mm_bias, h_y, None, y_perms, inv_n)
    assert got is not None and got.shape == (40,)
    assert calls == [10, 10, 10, 10]
    assert np.max(np.abs(got - _pooled_gain_floor_perms_njit(*args))) < 1e-12
