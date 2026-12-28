"""Regression tests for audit 13-F7..F18: benchmark-script helpers and the vectorised BorutaShap history updates."""

import os
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests._bench_ast import arg_expression, find_calls, keyword_values, parse_script

_BENCH = os.path.join(os.path.dirname(__file__), "..", "..", "src", "mlframe", "feature_selection", "_benchmarks")


def test_oof_r2_fails_loudly_when_a_recipe_cannot_be_applied(monkeypatch):
    """13-F7: a recipe that raises is reported, not silently dropped (which read as a no-op dR2)."""
    from mlframe.feature_selection._benchmarks.fs_quality import qual23_pure_form_resid_corr as q
    from mlframe.feature_selection.filters import engineered_recipes

    def boom(recipe, X, **_kwargs):
        """Always fail."""
        raise ValueError("bad recipe")

    monkeypatch.setattr(engineered_recipes, "apply_recipe", boom)
    X = pd.DataFrame({"a": np.arange(30.0), "b": np.arange(30.0) ** 2})
    y = pd.Series(np.arange(30.0))
    with pytest.raises(RuntimeError, match="1 of 1 recipes could not be applied"):
        q.oof_r2(X, y, [object()], ["a"], 0)
    assert np.isfinite(q.oof_r2(X, y, [], ["a", "b"], 0))


def test_family_walls_are_read_from_the_fitted_model():
    """13-F8: the per-family walls come from ``fe_family_wall_``, not from the (already cleared) global ledger."""
    from mlframe.feature_selection._benchmarks.profiling.family_scale import family_walls_of

    model = SimpleNamespace(fe_family_wall_={"a": {"wall_s": 2.349, "calls": 3}, "b": {"wall_s": 0.5, "calls": 1}})
    assert family_walls_of(model) == {"a": 2.35, "b": 0.5}
    assert family_walls_of(SimpleNamespace()) == {}


def test_nan_mismatch_is_not_hidden_by_nanmax():
    """13-F9: a cell NaN on one side only is counted, not ignored."""
    from mlframe.feature_selection._benchmarks.profiling.bench_binagg_oof_build import nan_mismatch_and_max_diff

    a = np.array([1.0, 2.0, np.nan, 4.0])
    b = np.array([1.0, np.nan, np.nan, 4.5])
    assert nan_mismatch_and_max_diff(a, b) == (1, 0.5)
    assert nan_mismatch_and_max_diff(a, a) == (0, 0.0)


def test_earlya_arms_are_labelled_by_the_env_value_set():
    """13-F10: EARLY_A=1 is the four-cascade arm; the label says which env value ran."""
    from mlframe.feature_selection._benchmarks.profiling.family_scale import early_a_arm_label

    assert early_a_arm_label(True).startswith("EARLY_A=1") and early_a_arm_label(False).startswith("EARLY_A=0")
    assert len(find_calls(parse_script(os.path.join(_BENCH, "profiling", "earlya_ab.py")), "F.early_a_arm_label", args=["flag"])) == 1


def test_redundant_picks_are_not_counted_as_noise():
    """13-F11: a correctly selected redundant copy is reported separately from noise."""
    from mlframe.feature_selection.shap_proxied_fs._benchmarks.bench_shap_proxied_residual_passes_default_flip import count_selected_roles

    assert count_selected_roles({"i", "r", "n"}, {"i"}, set(), {"r"}) == (1, 1)


def test_timing_arms_use_the_same_repeat_count():
    """13-F12/F13: both sides of each speedup ratio are timed with the same number of repeats."""
    scaling = parse_script(os.path.join(_BENCH, "..", "shap_proxied_fs", "_benchmarks", "bench_su_chance_scaling.py"))
    scaling_reps = [keyword_values(c)["reps"] for c in find_calls(scaling, "timed", arg_contains=(0, "veto_chance_edges"))]
    assert scaling_reps == [2, 2]
    gpu = parse_script(os.path.join(_BENCH, "profiling", "treeshap_gpu_profile.py"))
    numba_arm = find_calls(gpu, "best_of", arg_contains=(0, "treeshap_phi_base_numba"))
    assert len(numba_arm) == 1 and arg_expression(numba_arm[0], 1) == "args.repeats"


def test_stage_width_ab_refuses_to_compare_identical_code(monkeypatch):
    """13-F14: without the experimental flag the script exits instead of printing noise as an A/B result."""
    from mlframe.feature_selection.filters import _edge_pool

    monkeypatch.delattr(_edge_pool, "RELEASE_ENDED_STAGES", raising=False)
    for key in ("MLFRAME_FE_GPU_STRICT", "MLFRAME_CMI_GPU", "MLFRAME_FE_VRAM_F32", "MLFRAME_FE_GPU_DISCRETIZE", "MLFRAME_FE_GPU_BINNING"):
        monkeypatch.setenv(key, os.environ.get(key, "0"))  # the script setdefaults them; the monkeypatch undoes whatever it leaves behind
    with pytest.raises(SystemExit, match="RELEASE_ENDED_STAGES"):
        runpy.run_path(os.path.join(_BENCH, "profiling", "stage_width_ab.py"), run_name="__main__")


def _boruta_state(rng, n_cols=12, n_use=7):
    """Minimal BorutaShap-like state with a random subset of columns in random order."""
    names = [f"c{i}" for i in range(n_cols)]
    perm = rng.permutation(n_cols)
    cols = [names[i] for i in perm[:n_use]]
    return SimpleNamespace(
        order_={c: i for i, c in enumerate(names)},
        columns_=cols,
        ncols_=n_cols,
        X_feature_import_=rng.random(n_use),
        Shadow_feature_import_=rng.random(n_use),
        history_shadow_=np.zeros(n_cols),
        history_x_=np.zeros(n_cols),
        percentile=100,
    )


def test_vectorised_history_and_hits_match_the_per_column_loops():
    """13-F18: the index-array updates give exactly what the Python loops did."""
    from mlframe.feature_selection.boruta_shap import BorutaShap
    from mlframe.feature_selection.boruta_shap._shadow_stats import calculate_hits

    rng = np.random.default_rng(0)
    for _ in range(5):
        st = _boruta_state(rng)
        BorutaShap.update_importance_history(st)
        want_x, want_s = np.full(st.ncols_, np.nan), np.full(st.ncols_, np.nan)
        for i, col in enumerate(st.columns_):
            want_x[st.order_[col]] = st.X_feature_import_[i]
            want_s[st.order_[col]] = st.Shadow_feature_import_[i]
        np.testing.assert_array_equal(st.history_x_[-1], want_x)
        np.testing.assert_array_equal(st.history_shadow_[-1], want_s)
        hits = calculate_hits(st)
        want_hits = np.zeros(st.ncols_)
        thr = np.percentile(st.Shadow_feature_import_, 100)
        for i, col in enumerate(st.columns_):
            want_hits[st.order_[col]] += st.X_feature_import_[i] > thr
        np.testing.assert_array_equal(hits, want_hits)


def test_column_positions_rejects_an_unknown_column():
    """13-F18: a column missing from ``order_`` still raises KeyError like the dict lookup did."""
    from mlframe.feature_selection.boruta_shap._shadow_stats import column_positions

    st = SimpleNamespace(order_={"a": 0, "b": 1}, columns_=["a", "zzz"])
    with pytest.raises(KeyError):
        column_positions(st)
