"""Regression tests for the 2026-11-30 audit batch fs-filters-and-benches (10-F1, 10-F2, 13-F1, 14-F1, 15-F1, 28-F1, B-F1)."""

from __future__ import annotations

import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import numpy as np


def test_10_f1_fit_b_keeps_shrinkage_m(monkeypatch) -> None:
    """fit_B passes the same shrinkage m to every candidate instead of the previous candidate's train MI."""
    from mlframe.feature_selection._benchmarks.fe_operator_factory.wave2 import run_ops

    seen: list = []

    def fake_oof_fit(kind, XA, ya, cols, seed=0, K=6, m=0.0, **_kwargs):
        """Record the m used."""
        seen.append(m)
        return np.zeros(3), {}

    monkeypatch.setattr(run_ops, "oof_fit", fake_oof_fit)
    monkeypatch.setattr(run_ops, "_train_mi", lambda f, yb: 0.1)
    run_ops.fit_B(None, None, [0, 1, 2], None, 0, m=20.0)
    assert seen and all(v == 20.0 for v in seen)


def test_10_f2_kill_workers_terminates_running_task() -> None:
    """_kill_workers stops a worker that is mid-task, which executor.shutdown alone does not."""
    from mlframe.feature_selection._benchmarks.fs_hybrid._runner_pool import _kill_workers

    ex = ProcessPoolExecutor(max_workers=1)
    ex.submit(time.sleep, 120)
    ex.submit(int)
    deadline = time.perf_counter() + 30
    while not getattr(ex, "_processes", None) and time.perf_counter() < deadline:
        pass
    procs = list(ex._processes.values())
    assert procs
    _kill_workers(ex)
    ex.shutdown(wait=False, cancel_futures=True)
    assert all(not p.is_alive() for p in procs)


def test_13_f1_np_ratio_uses_original_rows() -> None:
    """The n/p router signal is computed from the full row count, not the probe's row cap."""
    from mlframe.feature_selection.boruta_shap._auto_dispatch import _probe_signals

    rng = np.random.default_rng(0)
    X = rng.standard_normal((6000, 4))
    y = (X[:, 0] > 0).astype(int)
    out = _probe_signals(X, y, True, 0)
    assert out["np_ratio"] == 6000 / 4


def test_14_f1_confirmation_gets_plugin_ii(monkeypatch) -> None:
    """The permutation confirmation receives the plug-in II array, not the Miller-Madow bias-subtracted one."""
    from mlframe.feature_selection.filters import cat_interactions as ci
    from mlframe.feature_selection.filters import _cat_interactions_step_stages as stg

    plug = np.array([0.5, 0.4])
    st = SimpleNamespace(ii_arr=plug.copy(), n_samples=100, state=SimpleNamespace(ii_stability={}))
    monkeypatch.setattr(ci, "_select_top_k_pairs", lambda **k: np.array([0, 1]))
    monkeypatch.setattr(ci, "_maybe_rerank_with_mm", lambda **k: (k["ii_arr"] - 0.3, k["selected_idx"]))
    monkeypatch.setattr(ci, "resolve_min_interaction_information", lambda cfg, n: 0.0)
    monkeypatch.setattr(ci, "_kfold_stability_filter", lambda **k: (k["selected_idx"], {}))
    monkeypatch.setattr(stg, "_selection_keep_mask", lambda cfg, ii, idx, fl: np.ones(len(idx), dtype=bool))
    stg._stage_select_survivors(st, None, None, None, None, None, None, None, None, 0, False, None, np.array([0, 1]), np.array([1, 2]))
    assert not np.allclose(st.ii_arr, plug)
    assert np.allclose(st.ii_arr_plugin, plug)


def test_15_f1_column_variances_device_permuted_order(monkeypatch) -> None:
    """Device branch of column_variances keeps call order for non-ascending column views of one matrix."""
    from mlframe.feature_selection.filters import _column_scan as cs

    fake = types.ModuleType("cupy")
    fake.asarray = np.asarray  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(cs, "variance_matrix_device", lambda d: np.var(np.asarray(d), axis=0))
    m = np.random.default_rng(0).standard_normal((50, 4)) * np.array([1.0, 2.0, 3.0, 4.0])
    cols = [m[:, j] for j in (0, 2, 1, 3)]
    got = cs.column_variances(cols, device=True)
    assert np.allclose(got, [np.var(c) for c in cols])


def test_28_f1_agglomerate_helpers_are_jitted() -> None:
    """The O(k^3) merge loop helpers are compiled and still merge the closest levels first."""
    from mlframe.feature_selection.filters.discretization import _categorical_target_fold as f

    import numba

    # Under NUMBA_DISABLE_JIT=1 (the nightly kernel-body coverage run) @njit returns the plain function, which has no py_func; the merge-order checks below still run.
    if not numba.config.DISABLE_JIT:
        assert hasattr(f._cheapest_pair, "py_func") and hasattr(f._merge_levels, "py_func")
    counts = np.array([[50.0, 50.0], [49.0, 51.0], [5.0, 95.0], [95.0, 5.0]])
    labels = f._agglomerate(counts, 1e9, 1)
    assert len(set(labels.tolist())) == 1
    labels = f._agglomerate(counts, 1.0, 4)
    assert labels[0] == labels[1] and labels[2] != labels[3]


def test_b_f1_mdlp_cuts_informative_tied_column() -> None:
    """An informative integer column with heavy ties gets MDLP cuts under the default significance-gated path."""
    from mlframe.feature_selection.filters.supervised_binning import mdlp_bin_edges

    rng = np.random.default_rng(0)
    x = rng.integers(0, 10, 5000).astype(float)
    y = (rng.random(5000) < x / 9).astype(int)
    edges = np.asarray(mdlp_bin_edges(x, y))
    assert len(edges) > 2
