"""Regression tests for the p2-batch-07 audit findings (13-F2..F7, 14-F2..F7, 15-F2..F5, 17-F1/F3, 18-F1, 19-F1/F2)."""

from __future__ import annotations

import pickle
import threading
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier


def test_13_f2_margin_gate_replays_reject_side_at_half() -> None:
    """The reject-side replay uses the fixed 0.5 reference of ``test_features``, not the calibrated accept-side ``null_p``."""
    from mlframe.feature_selection.boruta_shap._fit_explain import _tentative_near_boundary

    hits = np.array([3.0])
    assert _tentative_near_boundary(hits, [0], iteration=40, n_tests=1, pvalue=0.05, margin=0.5, null_p=0.05) is True


def _small_xy(n: int = 120, p: int = 6, seed: int = 0):
    """Seeded classification data with two informative columns."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"f{i}" for i in range(p)])
    y = ((1.5 * X["f0"] - X["f1"] + rng.normal(scale=0.5, size=n)) > 0).astype(int)
    return X, y


def test_13_f3_default_stop_file_is_disabled(tmp_path, monkeypatch) -> None:
    """A stray file named ``stop`` in the working directory no longer aborts a default fit."""
    from mlframe.feature_selection.boruta_shap import BorutaShap

    monkeypatch.chdir(tmp_path)
    (tmp_path / "stop").write_text("")
    X, y = _small_xy()
    b = BorutaShap(
        model=RandomForestClassifier(n_estimators=5, max_depth=3, n_jobs=1, random_state=0), importance_measure="permutation", n_trials=3, verbose=False
    )
    assert b.stop_file is None
    b.fit(X, y)
    assert b.n_trials_run_ == 3


def test_13_f4_premerge_frame_not_pickled() -> None:
    """``premerge_clusters`` keeps the caller frame transient: it is not serialised and ``Subset`` then fails clearly."""
    from mlframe.feature_selection.boruta_shap import BorutaShap

    X, y = _small_xy()
    X["dup"] = X["f0"] * 1.0001
    b = BorutaShap(
        model=RandomForestClassifier(n_estimators=5, max_depth=3, n_jobs=1, random_state=0),
        importance_measure="permutation",
        n_trials=3,
        premerge_clusters=True,
        verbose=False,
    )
    b.fit(X, y)
    assert getattr(b, "_premerge_active_", False)
    assert "_premerge_original_frame_" not in b.__getstate__()
    b2 = pickle.loads(pickle.dumps(b))  # nosec B301 -- unpickles the object this test pickled one call earlier, no untrusted data
    with pytest.raises(RuntimeError):
        b2.Subset()


def test_13_f5_near_noise_bootstrap_tolerates_nan_and_single_class() -> None:
    """``n_bootstrap`` scores per-column finite rows and skips single-class resamples instead of raising."""
    from mlframe.feature_selection.drop_near_noise_univariate_auc import drop_near_noise_univariate_auc

    rng = np.random.default_rng(0)
    n = 400
    y = (rng.random(n) < 0.5).astype(int)
    df = pd.DataFrame({"noise": rng.normal(size=n), "sig": y + rng.normal(scale=0.3, size=n)})
    df.loc[3, "noise"] = np.nan
    out = drop_near_noise_univariate_auc(df, y, n_bootstrap=10, random_state=0)
    assert "sig" not in out
    y_rare = np.zeros(n, dtype=int)
    y_rare[:2] = 1
    drop_near_noise_univariate_auc(df, y_rare, n_bootstrap=10, bootstrap_frac=0.1, random_state=0)


def test_13_f6_verify_against_tolerates_nan_derived() -> None:
    """``verify_against`` scores derived columns on their finite rows and keeps the raw column when no signal can be verified."""
    from mlframe.feature_selection.drop_raw_after_embedding import drop_raw_after_embedding

    rng = np.random.default_rng(1)
    n = 300
    y = (rng.random(n) < 0.5).astype(int)
    df = pd.DataFrame({"raw": y + rng.normal(scale=0.2, size=n), "city_te": y + rng.normal(scale=0.2, size=n)})
    df.loc[5, "city_te"] = np.nan
    safety: dict = {}
    out = drop_raw_after_embedding(df, {"raw": ["city_te"]}, verify_against=(y, 0.5), safety_report=safety)
    assert "raw" not in out.columns
    df["junk_te"] = np.nan
    out2 = drop_raw_after_embedding(df, {"raw": ["junk_te"]}, verify_against=(y, 0.5), safety_report=safety)
    assert "raw" in out2.columns and "raw" in safety


def test_13_f7_find_sample_stays_on_train_slice_in_test_mode() -> None:
    """``sample=True`` with ``train_or_test='test'`` draws only from the 70% train slice the surrogate was fitted on."""
    from mlframe.feature_selection.boruta_shap import BorutaShap

    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    X_boruta = pd.concat([X, X.rename(columns=lambda c: "shadow_" + c)], axis=1)
    b = BorutaShap(train_or_test="test", sample=True, random_state=0)
    b._train_or_test_ = "test"
    b.X_, b.X_boruta_, b.X_boruta_train_ = X, X_boruta, X_boruta.iloc[:210]
    b.preds_ = rng.normal(size=n)
    sample = b.find_sample()
    assert int(sample.index.max()) < 210


def _redundancy_fixture():
    """Columns a, b, c and z (== a): pair (a, b) is fully redundant with z, pair (b, c) is not."""
    rng = np.random.default_rng(3)
    n = 600
    a, b, c = (rng.integers(0, 4, n) for _ in range(3))
    data = np.stack([a, b, c, a], axis=1).astype(np.int32)
    nbins = np.array([4, 4, 4, 4], dtype=np.int32)
    y = rng.integers(0, 2, n).astype(np.int32)
    return data, nbins, y


def test_14_f2_redundancy_mode_penalty_pushes_redundant_pair_last() -> None:
    """In ``select_on='redundancy'`` (ascending order) a larger redundancy must rank a pair later, not first."""
    from mlframe.feature_selection.filters._cat_post_refine import _anti_redundancy_rerank
    from mlframe.feature_selection.filters.cat_interactions import CatFEConfig

    data, nbins, y = _redundancy_fixture()
    cfg = CatFEConfig(anti_redundancy_beta=0.5, select_on="redundancy")
    scored, sel = _anti_redundancy_rerank(
        factors_data=data,
        pairs_a=np.array([0, 1], dtype=np.int64),
        pairs_b=np.array([1, 2], dtype=np.int64),
        selected_idx=np.array([0, 1], dtype=np.int64),
        ii_arr=np.array([0.1, 0.1]),
        nbins=nbins,
        selected_so_far=[3],
        classes_y=y,
        cfg=cfg,
        dtype=np.int32,
        verbose=0,
    )
    assert scored[0] > scored[1]
    assert int(sel[0]) == 1


def test_14_f3_stage_keeps_raw_ii_statistic(monkeypatch) -> None:
    """The anti-redundancy stage ranks on the penalised score but leaves ``st.ii_arr`` the raw II used by confirmation and diagnostics."""
    from mlframe.feature_selection.filters import cat_interactions as ci
    from mlframe.feature_selection.filters._cat_interactions_step_stages import _stage_select_survivors
    from mlframe.feature_selection.filters.cat_interactions import CatFEConfig

    data, nbins, y = _redundancy_fixture()
    monkeypatch.setattr(ci, "_select_top_k_pairs", lambda **kw: np.array([0, 1], dtype=np.int64))
    monkeypatch.setattr(ci, "_maybe_rerank_with_mm", lambda **kw: (kw["ii_arr"], kw["selected_idx"]))
    cfg = CatFEConfig(anti_redundancy_beta=0.5, min_interaction_information=-1e9, n_folds_stability=0)
    st = SimpleNamespace(ii_arr=np.array([0.1, 0.1]), n_samples=len(y))
    out = _stage_select_survivors(
        st, [3], data, nbins, np.array([4]), y, np.array([0.5, 0.5]), cfg, np.int32, 0, False, None,
        np.array([0, 1], dtype=np.int64), np.array([1, 2], dtype=np.int64),
    )  # fmt: skip
    assert out is None
    np.testing.assert_array_equal(st.ii_arr, np.array([0.1, 0.1]))


def test_14_f4_bootstrap_ci_gathers_only_the_pair_columns(monkeypatch) -> None:
    """Each bootstrap replicate gathers just the two columns it reads, not the whole matrix."""
    from mlframe.feature_selection.filters import _cat_post_refine as m
    from mlframe.feature_selection.filters.cat_interactions import CatFEConfig

    data, nbins, y = _redundancy_fixture()
    widths: list = []
    real = m.merge_vars

    def spy(*args, **kw):
        """Record the column count of the matrix each merge sees."""
        widths.append(kw["factors_data"].shape[1])
        return real(*args, **kw)

    monkeypatch.setattr(m, "merge_vars", spy)
    cfg = CatFEConfig(bootstrap_ci_n_replicates=3)
    freqs = np.bincount(y).astype(np.float64) / len(y)
    ci = m._bootstrap_ii_cis(data, np.array([0]), np.array([1]), np.array([0]), nbins, y, freqs, cfg, np.int32, 0)
    assert (0, 1) in ci and widths and max(widths) == 2


def test_14_f6_bin_target_rejects_nan() -> None:
    """A continuous ``y`` with NaN raises instead of collapsing to a constant target."""
    from mlframe.feature_selection.filters._cat_pair_fe import _bin_target

    y = np.random.default_rng(0).normal(size=100)
    y[4] = np.nan
    with pytest.raises(ValueError):
        _bin_target(y)


def test_14_f7_duplicates_do_not_leak_into_the_test_split(monkeypatch) -> None:
    """The robustness bench injects duplicates AFTER the split, so no held-out row has an exact twin in train."""
    from mlframe.feature_selection.filters._benchmarks import bench_mdlp_robustness as b

    seen: dict = {}

    def fake_oos(x_tr, y_tr, x_te, y_te, edges):
        """Capture the train / test x values."""
        seen["tr"], seen["te"] = x_tr, x_te
        return 1.0, 3

    monkeypatch.setattr(b, "_oos_mse", fake_oos)
    b.run_robustness_one("pure_noise", 300, "dup_0.90", "quantile5", 0)
    assert not (set(seen["te"].tolist()) & set(seen["tr"].tolist()))
    assert seen["tr"].size > seen["te"].size * 3


def test_15_f2_cpt_sparse_cmi_matches_dense_and_handles_huge_kz() -> None:
    """The stratum-sparse CMI equals the dense plug-in, and a huge conditioning cardinality no longer allocates a dense table."""
    from mlframe.feature_selection.filters._cmi_perm_stop import _cmi_plugin_njit
    from mlframe.feature_selection.filters._conditional_permutation import _cmi_plugin_sparse, conditional_permutation_test

    rng = np.random.default_rng(0)
    n = 500
    x, y, z = (rng.integers(0, k, n).astype(np.int64) for k in (3, 2, 5))
    dense = float(_cmi_plugin_njit(x, y, z, 3, 2, 5))
    assert _cmi_plugin_sparse(x, y, z) == pytest.approx(dense, abs=1e-12)
    obs, p = conditional_permutation_test(x, y, z, 3, 2, 10**9, n_permutations=5, seed=0)
    assert obs == pytest.approx(dense, abs=1e-12) and 0.0 < p <= 1.0


def test_15_f3_replay_edges_reproduce_fit_codes() -> None:
    """The recipe edges bin rows exactly like ``_binarize_aggregate`` for uniform and heavily tied data."""
    from mlframe.feature_selection.filters._dynamic_cluster_discovery._dcd_metrics import _aggregate_fit_edges, _binarize_aggregate

    rng = np.random.default_rng(0)
    smooth = rng.normal(size=1000)
    tied = np.concatenate([np.zeros(300), rng.normal(size=700)])
    for vals in (smooth, tied):
        for method in ("quantile", "uniform"):
            codes = _binarize_aggregate(vals, method=method, n_bins=8, dtype=np.int64)
            edges = _aggregate_fit_edges(vals, method=method, n_bins=8)
            replay = np.searchsorted(edges[1:-1], vals, side="right")
            assert float((replay == codes).mean()) > 0.999


def test_15_f4_full_matrix_estimate_scales_with_key_sets(monkeypatch) -> None:
    """The broadcast estimate multiplies by the number of key sets, and caller-supplied key sets reach the blockwise path."""
    from mlframe.feature_selection.filters import _composite_group_agg_fe as m
    from mlframe.feature_selection.filters._composite_group_agg_blockwise import _composite_full_matrix_bytes

    assert _composite_full_matrix_bytes(1000, 3, 2, 4) == 3 * _composite_full_matrix_bytes(1000, 1, 2, 4)

    def sentinel(*a, **k):
        """Stands in for the blockwise scorer."""
        raise RuntimeError("blockwise")

    monkeypatch.setattr(m, "composite_group_agg_top_blockwise", sentinel)
    monkeypatch.setenv("MLFRAME_COMPOSITE_BLOCK_MB", "0.001")
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame({"a": rng.integers(0, 5, n), "b": rng.integers(0, 5, n), "x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y = (X["x1"] + rng.normal(size=n) > 0).astype(int).to_numpy()
    with pytest.raises(RuntimeError, match="blockwise"):
        m.hybrid_composite_group_agg_fe(X, y, group_col_sets=[("a", "b")], num_cols=["x1", "x2"])


def test_15_f5_arena_readers_wait_for_the_column_being_written() -> None:
    """A reader that sees a name mid-write blocks until the column is fully written instead of reading uninitialised memory."""
    from mlframe.feature_selection.filters._column_arena import ColumnArena

    started, release = threading.Event(), threading.Event()

    class Slow(np.ndarray):
        """ndarray whose slice assignment pauses mid-write."""

        def __setitem__(self, key, value):
            """Signal the start of the write and wait for the release before storing."""
            started.set()
            release.wait(5)
            super().__setitem__(key, value)

    arena = ColumnArena(8)
    arena._chunks.append(np.zeros((64, 8), dtype=np.float32).view(Slow))
    writer = threading.Thread(target=lambda: arena.append("f", np.ones(8, dtype=np.float32)))
    writer.start()
    assert started.wait(5)
    got: dict = {}

    def reader() -> None:
        """Membership test then read."""
        got["in"] = "f" in arena
        got["col"] = np.array(arena.column("f"))

    r = threading.Thread(target=reader)
    r.start()
    r.join(0.3)
    still_blocked = r.is_alive()
    release.set()
    writer.join(5)
    r.join(5)
    assert still_blocked
    assert got["in"] is True and bool(np.all(got["col"] == 1.0))


def test_17_f1_auto_mode_does_not_warm_throughput_caches(monkeypatch) -> None:
    """The auto verdict uses a fixed rate, so it must not run the throughput warm-up sweep."""
    from mlframe.feature_selection.filters import _fe_synergy_exhaustive as m

    def boom() -> None:
        """Fails if a warm-up runs."""
        raise AssertionError("warm-up ran in auto mode")

    monkeypatch.setattr(m, "warm_exhaustive_throughput_cache", boom)
    monkeypatch.setattr(m, "warm_exhaustive_cpu_throughput_cache", boom)
    ok, reason = m.decide_exhaustive_sweep(SimpleNamespace(fe_synergy_exhaustive="auto"), n_samples=1000, n_raw=10, verbose=0)
    assert isinstance(reason, str)
    assert isinstance(ok, bool)


def test_17_f3_hash_memo_sees_in_place_refill() -> None:
    """An operand refilled in place (same object, shape, dtype) gets a fresh hash, not the memoised one."""
    from mlframe.feature_selection.filters import _fe_resident_operands as R

    R.clear_hash_memo()
    buf = np.arange(1000, dtype=np.float32)
    h1 = R._content_hash_memoized(buf)
    assert R._content_hash_memoized(buf) == h1
    buf[:] = 7.0
    assert R._content_hash_memoized(buf) != h1
    R.clear_hash_memo()


def test_18_f1_seeder_prefetch_cancels_replaced_job_and_normalises_key(monkeypatch) -> None:
    """A replaced queued seeder job is cancelled, and the same target codes in another dtype hash to one key."""
    from concurrent.futures import ThreadPoolExecutor

    from mlframe.feature_selection.filters import _gbm_seeder_prefetch as P
    from mlframe.feature_selection.filters import _surrogate_interaction_seeder as S
    from mlframe.feature_selection.filters._mrmr_fe_step import _helpers as H

    data = np.arange(40, dtype=np.int32).reshape(10, 4)
    codes = np.array([0, 1] * 5)
    assert P._key(data, codes.astype(np.int32), [0, 1], {}) == P._key(data, codes.astype(np.int64), [0, 1], {})

    gate = threading.Event()
    monkeypatch.setattr(S, "surrogate_gbm_interaction_seeds", lambda *a, **k: gate.wait(5))
    monkeypatch.setattr(H, "_non_numeric_column_indices", lambda X, cols: [])
    monkeypatch.setattr(P, "seeder_candidates", lambda *a, **k: [0, 1])
    monkeypatch.setattr(P, "seeder_kwargs", lambda self: {})
    ex = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(P, "_EXECUTOR", ex)
    owner = SimpleNamespace(fe_gbm_seeder_enable=True)
    try:
        futs = []
        for k in range(3):
            P.prefetch_surrogate_seeds(
                owner, num_fs_steps=0, data=data + k, cols=["a", "b", "c", "d"], X=None, target_indices=[3], categorical_vars=[], classes_y=codes
            )
            futs.append(P._PENDING[id(owner)][-1])
        assert futs[1].cancelled()
    finally:
        gate.set()
        P.drop_prefetched(owner)
        ex.shutdown(wait=True)


def test_19_f1_nan_query_is_neutral_percentile_rank() -> None:
    """A NaN query ranks 0.5 (neutral); infinities keep the group ends."""
    from mlframe.feature_selection.filters._grouped_quantile_ranks import _pct_rank_in_sorted

    out = _pct_rank_in_sorted(np.arange(10.0), np.array([np.nan, np.inf, -np.inf, 3.0]))
    np.testing.assert_allclose(out, [0.5, 1.0, 0.0, 0.35])


def test_19_f2_second_hinge_leg_needs_a_new_slope_change() -> None:
    """One true kink yields one breakpoint: a cut beside it no longer passes by re-explaining the first kink."""
    from mlframe.feature_selection.filters._hinge_basis_fe import _detect_hinge_breakpoints

    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 2.0, 3000)
    y = x + 3.0 * np.maximum(x - 0.5, 0.0) + 0.5 * rng.normal(size=3000)
    assert len(_detect_hinge_breakpoints(x, y, max_breakpoints=2)) == 1
