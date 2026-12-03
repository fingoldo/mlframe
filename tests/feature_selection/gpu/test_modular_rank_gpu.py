"""The GPU ranking of the modular-scan pairs and triples matches the njit kernels, and the pair/triple selection does not depend on the backend."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from mlframe.feature_selection.filters import _pairwise_modular_fe as pm
from mlframe.feature_selection.filters import _pairwise_modular_rank_gpu as rg

_MODS = np.array([2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 23, 24, 32], dtype=np.int64)


def _needs_gpu():
    """Skip when no usable CUDA device is visible to the project."""
    if not rg._gpu_available():
        pytest.skip("no usable CUDA device")


def _frame(p: int, n: int = 3000, seed: int = 1):
    """Integer columns with a planted (x0 + x5) mod 3 target."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.integers(0, 30, size=(n, p)), columns=[f"x{i}" for i in range(p)])
    y = ((X["x0"].to_numpy() + X["x5"].to_numpy()) % 3).astype(int)
    return X, y


def test_gpu_pair_scores_match_the_cpu_kernel():
    """Pair scores from the CUDA kernel equal the njit kernel's up to float summation order, and the top pairs agree."""
    _needs_gpu()
    X, y = _frame(40)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mat, ysub = pm._rank_subsample(cols, arrs, pm.encode_y_for_classif_mi(y), 0)
    pairs = np.array(list(itertools.combinations(range(len(cols)), 2)), dtype=np.int64)
    ia, ib = pairs[:, 0].copy(), pairs[:, 1].copy()
    n_cls = int(ysub.max()) + 1
    cpu = pm._residue_rank_scores(mat, ia, ib, _MODS, ysub, n_cls)
    gpu = rg.residue_rank_scores_gpu(mat, ia, ib, None, _MODS, ysub, n_cls)
    assert gpu is not None
    assert float(np.max(np.abs(cpu - gpu))) < 1e-10
    assert set(np.argsort(-cpu, kind="stable")[:10]) == set(np.argsort(-gpu, kind="stable")[:10])


def test_gpu_triple_scores_match_the_cpu_kernel():
    """Triple scores from the CUDA kernel equal the njit kernel's up to float summation order."""
    _needs_gpu()
    X, y = _frame(16)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mat, ysub = pm._rank_subsample(cols, arrs, pm.encode_y_for_classif_mi(y), 0)
    tr = np.array(list(itertools.combinations(range(len(cols)), 3)), dtype=np.int64)
    ia, ib, ic = tr[:, 0].copy(), tr[:, 1].copy(), tr[:, 2].copy()
    n_cls = int(ysub.max()) + 1
    cpu = pm._residue_rank_scores3(mat, ia, ib, ic, _MODS, ysub, n_cls)
    gpu = rg.residue_rank_scores_gpu(mat, ia, ib, ic, _MODS, ysub, n_cls)
    assert gpu is not None
    assert float(np.max(np.abs(cpu - gpu))) < 1e-10


def test_selection_is_the_same_on_both_backends(monkeypatch):
    """The selected pairs and triples are the same whichever backend ranks them, and the planted pair is among them."""
    _needs_gpu()
    X, y = _frame(60)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    yi = pm.encode_y_for_classif_mi(y)
    picks = {}
    for backend in ("cpu", "gpu"):
        monkeypatch.setattr(rg, "rank_backend_choice", lambda n_work, _b=backend, **_k: _b)
        picks[backend] = (
            pm._select_pairs_by_residue_score(cols, arrs, yi, pm.COARSE_MODULI, 0, 24),
            pm._select_triples_by_residue_score(cols[:20], arrs, yi, pm.COARSE_MODULI, 0, 50),
        )
    assert picks["cpu"] == picks["gpu"]
    assert ("x0", "x5") in picks["gpu"][0]


def test_backend_heuristic_switches_at_the_measured_crossover():
    """Below the measured crossover the heuristic routes to the CPU kernels, above it to the GPU."""
    assert rg._rank_fallback_choice(100) == "cpu"
    assert rg._rank_fallback_choice(250_000) == "gpu"


@pytest.mark.parametrize("version", sorted(rg._KERNEL_SOURCES))
@pytest.mark.parametrize("wide", [False, True], ids=["int32-values", "int64-values"])
def test_every_kernel_version_matches_the_cpu_kernels(monkeypatch, version, wide):
    """Every kept kernel version, in both value widths, reproduces the njit pair and triple scores; the widths differ only in the type of the column values."""
    _needs_gpu()
    monkeypatch.setattr(rg, "_kernel_version", lambda: version)
    monkeypatch.setattr(rg, "_INT32_PRODUCT_LIMIT", 0 if wide else 2**31 - 1)
    X, y = _frame(14, n=1500)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mat, ysub = pm._rank_subsample(cols, arrs, pm.encode_y_for_classif_mi(y), 0)
    n_cls = int(ysub.max()) + 1
    pairs = np.array(list(itertools.combinations(range(len(cols)), 2)), dtype=np.int64)
    tr = np.array(list(itertools.combinations(range(len(cols)), 3)), dtype=np.int64)
    cpu_p = pm._residue_rank_scores(mat, pairs[:, 0].copy(), pairs[:, 1].copy(), _MODS, ysub, n_cls)
    gpu_p = rg.residue_rank_scores_gpu(mat, pairs[:, 0].copy(), pairs[:, 1].copy(), None, _MODS, ysub, n_cls)
    cpu_t = pm._residue_rank_scores3(mat, tr[:, 0].copy(), tr[:, 1].copy(), tr[:, 2].copy(), _MODS, ysub, n_cls)
    gpu_t = rg.residue_rank_scores_gpu(mat, tr[:, 0].copy(), tr[:, 1].copy(), tr[:, 2].copy(), _MODS, ysub, n_cls)
    assert gpu_p is not None and gpu_t is not None
    assert float(np.max(np.abs(cpu_p - gpu_p))) < 1e-10
    assert float(np.max(np.abs(cpu_t - gpu_t))) < 1e-10


def test_negative_values_keep_the_floored_residue(monkeypatch):
    """Columns with negative values give the same scores as the CPU kernel on every version: a difference and a negative sum use the floored (non-negative) residue."""
    _needs_gpu()
    rng = np.random.default_rng(5)
    n, p = 1200, 8
    mat = rng.integers(-40, 40, size=(p, n)).astype(np.int64)
    ysub = ((mat[0] - mat[3]) % 5).astype(np.int64)
    pairs = np.array(list(itertools.combinations(range(p), 2)), dtype=np.int64)
    n_cls = int(ysub.max()) + 1
    cpu = pm._residue_rank_scores(mat, pairs[:, 0].copy(), pairs[:, 1].copy(), _MODS, ysub, n_cls)
    for version in sorted(rg._KERNEL_SOURCES):
        monkeypatch.setattr(rg, "_kernel_version", lambda v=version: v)
        gpu = rg.residue_rank_scores_gpu(mat, pairs[:, 0].copy(), pairs[:, 1].copy(), None, _MODS, ysub, n_cls)
        assert gpu is not None and float(np.max(np.abs(cpu - gpu))) < 1e-10, f"kernel version {version} differs on negative values"


def test_kernel_fault_returns_none_so_the_caller_uses_the_cpu_kernel(monkeypatch):
    """A failing kernel launch returns None (the caller ranks on the CPU kernel) and does not end the request."""
    _needs_gpu()
    X, y = _frame(20)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mat, ysub = pm._rank_subsample(cols, arrs, pm.encode_y_for_classif_mi(y), 0)
    pairs = np.array(list(itertools.combinations(range(len(cols)), 2)), dtype=np.int64)
    ia, ib = pairs[:, 0].copy(), pairs[:, 1].copy()
    n_cls = int(ysub.max()) + 1

    def broken(*args, **kwargs):
        """Stand-in for a kernel that cannot launch."""
        raise RuntimeError("launch failed")

    monkeypatch.setattr(rg, "_get_kernel", broken)
    assert rg.residue_rank_scores_gpu(mat, ia, ib, None, _MODS, ysub, n_cls) is None


def test_column_matrix_beyond_the_vram_budget_is_refused(monkeypatch):
    """With a free-memory figure too small for the column matrix and table, the device path returns None (the CPU kernel runs); with the real figure it runs."""
    _needs_gpu()
    X, y = _frame(20)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mat, ysub = pm._rank_subsample(cols, arrs, pm.encode_y_for_classif_mi(y), 0)
    pairs = np.array(list(itertools.combinations(range(len(cols)), 2)), dtype=np.int64)
    ia, ib = pairs[:, 0].copy(), pairs[:, 1].copy()
    n_cls = int(ysub.max()) + 1
    monkeypatch.setattr(rg, "device_room", lambda cp: 1024)
    assert rg.residue_rank_scores_gpu(mat, ia, ib, None, _MODS, ysub, n_cls) is None
    monkeypatch.undo()
    assert rg.residue_rank_scores_gpu(mat, ia, ib, None, _MODS, ysub, n_cls) is not None


def test_over_budget_candidates_stream_in_blocks_and_match():
    """With the VRAM budget forced to nothing the candidates are scored in blocks, each uploading only its columns, and the scores equal the unblocked call."""
    _needs_gpu()
    X, y = _frame(30)
    cols = list(X.columns)
    arrs = {c: np.asarray(X[c]) for c in cols}
    mat, ysub = pm._rank_subsample(cols, arrs, pm.encode_y_for_classif_mi(y), 0)
    pairs = np.array(list(itertools.combinations(range(len(cols)), 2)), dtype=np.int64)
    ia, ib = pairs[:, 0].copy(), pairs[:, 1].copy()
    n_cls = int(ysub.max()) + 1
    whole = rg.residue_rank_scores_gpu(mat, ia, ib, None, _MODS, ysub, n_cls)
    assert whole is not None
    blocked = rg._score_candidate_blocks(mat, ia, ib, None, _MODS, ysub, n_cls)
    assert blocked is not None
    assert np.array_equal(np.asarray(blocked), np.asarray(whole))
