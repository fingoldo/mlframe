"""The batched conditional pass of the engineered accuracy gate decides like the per-column host probe.

Each Fourier / chirp candidate is probed against its raw source plus that source's surviving base siblings. The batch groups the candidates
by that base width and fits them in the fused fold kernel; its keep decisions must equal ``measure_feature_uplift``'s on the same rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

cp = pytest.importorskip("cupy")

from mlframe.feature_selection.filters._fe_accuracy_gate import _FE_UPLIFT_MIN, measure_feature_uplift
from mlframe.feature_selection.filters._fe_accuracy_gate_batched_designs import batched_conditional_uplifts, batched_uplift_designs
from mlframe.feature_selection.filters._gpu_policy import cuda_available_for_run

if not cuda_available_for_run():
    pytest.skip("the batched gate probe needs a CUDA device", allow_module_level=True)


def _pool(n: int = 12000, n_src: int = 16, seed: int = 3) -> tuple:
    """``(designs, engs, base_of, y)``: sources with 0 to 3 sibling columns, three sin/cos frequencies per source, a target driven by some of them."""
    rng = np.random.default_rng(seed)
    srcs = [rng.standard_normal(n).astype(np.float32) for _ in range(n_src)]
    logit = np.sin(2.5 * srcs[0]) + srcs[1] ** 2 - 1 + 0.8 * np.cos(3 * srcs[2]) + 0.5 * srcs[3]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(np.int64)
    designs = [[srcs[i]] + [(srcs[i] ** 2 - 1 + 0.01 * j).astype(np.float32) for j in range(i % 4)] for i in range(n_src)]
    engs, base_of = [], []
    for i in range(n_src):
        for f in (1.0, 2.5, 3.0):
            engs += [np.sin(f * srcs[i]).astype(np.float32), np.cos(f * srcs[i]).astype(np.float32)]
            base_of += [i, i]
    return designs, engs, base_of, y


def test_keep_decisions_equal_the_per_column_probe():
    """Every candidate is decided by the batch, and each decision equals the host probe's on the same seeded rows."""
    designs, engs, base_of, y = _pool()
    seed = 0
    rows = np.random.default_rng(seed).choice(y.size, 5000, replace=False)
    got = batched_conditional_uplifts([[c[rows] for c in d] for d in designs], [e[rows] for e in engs], base_of, y, rows, seed=seed)
    assert got is not None and got.shape == (len(engs),)
    assert np.isfinite(got).all(), "a finite pool of base width at most 4 must be decided entirely by the batch"
    host = np.array([measure_feature_uplift(np.column_stack(designs[b])[rows], e[rows], y[rows], classification=True, seed=seed) for e, b in zip(engs, base_of)])
    assert np.array_equal(got >= _FE_UPLIFT_MIN, host >= _FE_UPLIFT_MIN)
    assert 0 < int((host >= _FE_UPLIFT_MIN).sum()) < len(engs), "the pool must hold both kept and dropped candidates"
    assert float(np.max(np.abs(got - host))) < 1e-3


def test_a_candidate_with_a_non_finite_value_is_left_to_the_host():
    """A NaN on the drawn rows gives the host probe rows of its own, so the batch leaves that candidate undecided."""
    designs, engs, base_of, y = _pool(n=6000, n_src=4)
    rows = np.arange(y.size)
    engs = [e.copy() for e in engs]
    engs[1][7] = np.nan
    got = batched_conditional_uplifts(designs, engs, base_of, y, rows, seed=0)
    assert got is not None
    assert np.isnan(got[1]) and np.isfinite(np.delete(got, 1)).all()


def test_a_base_too_wide_for_the_kernel_is_left_to_the_host():
    """A base of MAX_K columns cannot take one more column in the kernel; its candidates stay undecided, the others are decided."""
    from mlframe.feature_selection.filters._fe_accuracy_gate_kernel import MAX_K
    from mlframe.feature_selection.filters._fe_accuracy_gate_batched_designs import shared_probe_folds

    rng = np.random.default_rng(0)
    n = 3000
    y = (rng.random(n) < 0.5).astype(np.int64)
    narrow = [rng.standard_normal(n).astype(np.float32)]
    wide = [rng.standard_normal(n).astype(np.float32) for _ in range(MAX_K)]
    engs = [rng.standard_normal(n).astype(np.float32) for _ in range(2)]
    y_enc, folds = shared_probe_folds(y, np.arange(n), seed=0)
    got = batched_uplift_designs([narrow, wide], engs, y_enc.astype(np.float64), folds=folds, base_of=[0, 1])
    assert got is not None and np.isfinite(got[0]) and np.isnan(got[1])


def test_the_fourier_pass_uses_the_batch_and_keeps_the_host_decisions(monkeypatch):
    """The gate's second pass reads the batch for every covered candidate and drops the same columns as with the batch switched off."""
    from mlframe.feature_selection.filters._mrmr_fit_impl._fit_impl_stages import _engineered_gates as G

    designs, engs, base_of, y = _pool(n=8000, n_src=8)
    X = pd.DataFrame({f"s{i}": d[0] for i, d in enumerate(designs)})
    surviving: dict = {}
    for i, d in enumerate(designs):
        for j, c in enumerate(d[1:]):
            X[f"s{i}__He2_{j}"] = c
            surviving.setdefault(f"s{i}", []).append(f"s{i}__He2_{j}")
    gate_cols = []
    for k, (e, b) in enumerate(zip(engs, base_of)):
        X[f"s{b}__fou{k}"] = e
        gate_cols.append((f"s{b}__fou{k}", f"s{b}", True))
    monkeypatch.setattr("mlframe.feature_selection.filters._fe_accuracy_gate_batched._use_device", lambda n, **kw: True)
    seen: list = []
    real = G._batched_fourier_uplifts
    monkeypatch.setattr(G, "_batched_fourier_uplifts", lambda *a, **k: seen.append(real(*a, **k)) or seen[-1])
    with_batch = sorted(G._gate_fourier_columns(X, gate_cols, surviving, y, 0, None, True))
    assert seen and len(seen[0]) == len(gate_cols), "every candidate of a finite binary pool must be decided by the batch"
    monkeypatch.setenv("MLFRAME_GATE_BATCHED", "0")
    without = sorted(G._gate_fourier_columns(X, gate_cols, surviving, y, 0, None, True))
    assert seen[-1] == {}
    assert with_batch == without and 0 < len(without) < len(gate_cols)
