"""The device JMIM folds a chunk of references in one launch (one histogram per reference into one zeroed buffer, then one scoring kernel) and gives the per-reference route's scores up to
the order of the entropy sums."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import _need_cuda

cp = pytest.importorskip("cupy")

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _need_cuda(), reason="no CUDA")]

from mlframe.feature_selection.filters import _device_sort_safe as D
from mlframe.feature_selection.filters import _fe_batched_mi_cmi_hist as H
from mlframe.feature_selection.filters import _jmim_fold_gpu as F
from mlframe.feature_selection.filters import _orthogonal_jmim_fe as J


def _inputs(n: int, k: int, r: int, ky: int, seed: int):
    """Binned candidates (one informative), references of several cardinalities and a target of ``ky`` classes."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, ky, n).astype(np.int64)
    eng = [rng.integers(0, 8, n).astype(np.uint8) for _ in range(k)]
    eng[0] = ((y * 3 + rng.integers(0, 3, n)) % 8).astype(np.uint8)
    kz = [int(v) for v in rng.integers(2, 9, r)]
    sel = [rng.integers(0, c, n).astype(np.uint8) for c in kz]
    return eng, [8] * k, y, ky, sel, kz


@pytest.mark.parametrize("n, k, r, ky, seed", [(4000, 5, 4, 2, 0), (6000, 40, 7, 3, 1), (3001, 3, 1, 4, 2)])
def test_the_fold_equals_the_per_reference_route(monkeypatch, n, k, r, ky, seed):
    """Same counts and the same table entropy: the folded scores equal the per-reference histogram route up to the order of the sums, and rank the candidates alike."""
    args = _inputs(n, k, r, ky, seed)
    monkeypatch.setenv("MLFRAME_FE_GPU_FUSE_CMI_ENTROPY", "0")  # the histogram route on both sides
    folded = J._jmim_scores_device(*args)
    monkeypatch.setattr(J, "_fold_applies", lambda *_a: False)
    per_reference = J._jmim_scores_device(*args)
    assert folded is not None and per_reference is not None
    np.testing.assert_allclose(folded, per_reference, rtol=1e-12, atol=1e-14)
    assert list(np.argsort(-folded, kind="stable")) == list(np.argsort(-per_reference, kind="stable"))
    assert folded[0] > np.max(folded[1:])  # the informative candidate keeps its lead


def test_a_group_is_one_zero_fill_and_one_scoring_launch(monkeypatch):
    """Every reference of a group counts into the group's buffer (no fresh buffer per histogram, no entropy reduction per reference) and one fold launch scores the group; a room that
    holds two references per group gives two groups for four references, and the scores of one group."""
    args = _inputs(5000, 6, 4, 2, 3)
    monkeypatch.setenv("MLFRAME_FE_GPU_FUSE_CMI_ENTROPY", "0")
    whole = J._jmim_scores_device(*args)
    folds, fresh, reduced = [], [], []
    real_fold, real_counts, real_rows = F.fold_refs, H._batched_joint_counts2, H._rows_entropy_and_k
    monkeypatch.setattr(F, "fold_refs", lambda cp_, counts, *a: (folds.append(int(counts.shape[0])), real_fold(cp_, counts, *a))[1])
    monkeypatch.setattr(H, "_batched_joint_counts2", lambda *a, out=None: (fresh.append(out is None), real_counts(*a, out=out))[1])
    monkeypatch.setattr(H, "_rows_entropy_and_k", lambda *a: (reduced.append(1), real_rows(*a))[1])
    import mlframe.feature_selection.filters._fe_batched_mi_cmi as C

    monkeypatch.setattr(C, "_batched_joint_counts2", H._batched_joint_counts2)
    stride = 6 * 8 * 2 * max(args[5])  # the cells of one reference: candidates x kx x ky x the widest kz
    real_room = D.device_room
    monkeypatch.setattr(D, "device_room", lambda cp_: 4 * 2 * stride * 4 + 3 if _in_fold() else real_room(cp_))  # the fold takes a quarter of the room: two references a group
    grouped = J._jmim_scores_device(*args)
    assert folds == [2, 2], folds
    assert fresh and not any(fresh) and reduced == []
    np.testing.assert_allclose(grouped, whole, rtol=1e-12, atol=1e-14)


def _in_fold() -> bool:
    """Whether the caller is the fold's group sizing (the room of the candidate block and reference chunks stays the real one)."""
    import sys

    f = sys._getframe(2)
    return f.f_code.co_name == "_fold_chunk"
