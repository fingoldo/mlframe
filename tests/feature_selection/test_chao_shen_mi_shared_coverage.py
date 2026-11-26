"""AUD23-22: the three Chao-Shen MI implementations (``_chao_shen.chao_shen_mi``, ``mi_chao_shen``, ``compute_mi_cs_from_classes``) must agree on one table: one Good-Turing coverage from the joint
table applied to all three entropy terms (a per-term coverage left a deterministic residual that inflated MI on sparse joints)."""

import numpy as np
import pytest

from mlframe.feature_selection.filters._chao_shen import chao_shen_mi
from mlframe.feature_selection.filters.info_theory._class_mi_kernels import compute_mi_cs_from_classes
from mlframe.feature_selection.filters.info_theory._entropy_kernels import mi_chao_shen


def _sparse_table(seed, n=300, kx=40, ky=25):
    """A dependent x and y over many cells: the joint is sparse (singletons) while the marginals are not, so the coverage choice changes the MI."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, kx, n)
    y = (x * 5 // 8 + rng.integers(0, 4, n)) % ky
    return x.astype(np.int32), y.astype(np.int32)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_three_implementations_give_the_same_mi_on_a_sparse_table(seed):
    """Reference: the shared-coverage ``chao_shen_mi``; the two production kernels must equal it."""
    x, y = _sparse_table(seed)
    ref = chao_shen_mi(x, y)
    data = np.column_stack([x, y]).astype(np.int32)
    nbins = np.array([int(x.max()) + 1, int(y.max()) + 1], dtype=np.int64)
    got_kernel = mi_chao_shen(data, np.array([0]), np.array([1]), nbins)
    assert ref > 0.5, "the table must carry a dependence, or the three agree on 0 whatever the coverage"
    fx = np.bincount(x, minlength=int(nbins[0])) / len(x)
    fy = np.bincount(y, minlength=int(nbins[1])) / len(y)
    got_classes = compute_mi_cs_from_classes(x.astype(np.int64), fx, y.astype(np.int64), fy)
    assert got_kernel == pytest.approx(ref, abs=1e-9)
    assert got_classes == pytest.approx(ref, abs=1e-9)


def test_an_all_singleton_joint_falls_back_to_the_local_plug_in_per_term():
    """Every cell seen once: coverage is 0, each term falls back locally (the reference's -1 sentinel) and all three still agree."""
    x = np.arange(50, dtype=np.int32)
    y = (np.arange(50, dtype=np.int32) * 7) % 50
    ref = chao_shen_mi(x, y)
    data = np.column_stack([x, y]).astype(np.int32)
    nbins = np.array([50, 50], dtype=np.int64)
    assert mi_chao_shen(data, np.array([0]), np.array([1]), nbins) == pytest.approx(ref, abs=1e-9)
    fx = np.full(50, 1 / 50)
    assert compute_mi_cs_from_classes(x.astype(np.int64), fx, y.astype(np.int64), fx) == pytest.approx(ref, abs=1e-9)
